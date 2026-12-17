"""CR35 v5 kinematic environment using the Windows C++ controller DLL."""
import ctypes as ct
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
FORMAL = ROOT / 'runs' / 'joint_delta_avoidance_v1' / 'formal'
V5 = FORMAL / 'v5'
LONG = FORMAL / 'long500k' / 'run'
DLL = ROOT.parent / 'build' / 'controller' / 'Release' / 'cr35_sim.dll'
sys.path.insert(0, str(V5))
from index import Task, default_cfg, records, read, save, sha, verify, ref
from cr35_env import _quat_error
from trajectory import replay, separation

# Same synthetic limits as the original offline generator test, SI units.
LIMITS = (1.0, 2.0, 10.0)
TIMESTEPS = 100
DT = 0.001


class Controller:
    def __init__(self, limits=LIMITS):
        self.lib = ct.CDLL(str(DLL))
        vec = np.ctypeslib.ndpointer(dtype=np.float64, shape=(6,), flags='C_CONTIGUOUS')
        block = np.ctypeslib.ndpointer(dtype=np.float64, shape=(100, 4, 6), flags='C_CONTIGUOUS')
        self.lib.cr35_create.argtypes = [vec] * 6
        self.lib.cr35_create.restype = ct.c_void_p
        self.lib.cr35_advance.argtypes = [ct.c_void_p, vec, block]
        self.lib.cr35_advance.restype = ct.c_char_p
        self.lib.cr35_destroy.argtypes = [ct.c_void_p]
        self.lib.cr35_destroy.restype = None
        self.limits = [np.full(6, v, dtype=np.float64) for v in limits]
        self.handle = None

    def reset(self, q, lower, upper):
        self.close()
        arrays = [np.ascontiguousarray(v, dtype=np.float64) for v in [q, lower, upper]]
        self.handle = self.lib.cr35_create(*arrays, *self.limits)
        if not self.handle:
            raise ValueError('invalid simulation configuration')

    def advance(self, action):
        block = np.empty((TIMESTEPS, 4, 6), dtype=np.float64)
        error = self.lib.cr35_advance(self.handle, np.ascontiguousarray(action, dtype=np.float64), block)
        if error:
            self.close()
            raise RuntimeError(error.decode())
        return block

    def close(self):
        if self.handle:
            self.lib.cr35_destroy(self.handle)
            self.handle = None


class RuckigEnv(Task):
    """Each decision consumes 100 checked 1 ms references, stopping at first contact."""
    def __init__(self, seed=101, limits=LIMITS, delay_steps=0, noise_m=0.0, trace=False):
        if delay_steps < 0 or int(delay_steps) != delay_steps or noise_m < 0:
            raise ValueError('invalid observation perturbation')
        self.controller = Controller(limits)
        self.delay_steps = int(delay_steps)
        self.noise_m = noise_m
        self.sensor_seed = seed
        self.trace = trace
        config = default_cfg()
        config['sim_hz'] = 1000
        super().__init__(seed, config)
        if self.control_hz != 10 or not np.allclose(self.action_scale, .03):
            raise ValueError('expected 10 Hz normalized 0.03 rad joint deltas')

    def close(self):
        self.controller.close()
        super().close()

    def reset(self, *, seed=None, options=None):
        obs, info = super().reset(seed=seed, options=options)
        self.controller.reset(self.joints, self.lower_limits, self.upper_limits)
        self.sensor = np.random.default_rng([self.sensor_seed, self.s['scenario_id']])
        self.sensor_frames = []
        self.last_observed = None
        self.blocks = []
        self.peak = np.zeros(3)
        self.error_sq = 0.0
        self.end_error_sq = 0.0
        self.sample_count = 0
        self.terminal = False
        return self.observe(obs), info

    def observe(self, obs):
        # Only the policy sees the delayed, noisy skeleton. Contacts/reward always use truth.
        if not self.delay_steps and not self.noise_m:
            return obs
        xyz = self.previous_human_keypoints.copy()
        xyz += self.sensor.normal(0., self.noise_m, xyz.shape)
        self.sensor_frames.append(xyz)
        if len(self.sensor_frames) > self.delay_steps + 1:
            self.sensor_frames.pop(0)
        points = self.sensor_frames[0]
        velocity = np.zeros_like(points) if self.last_observed is None else (
            points - self.last_observed) * self.control_hz
        self.last_observed = points
        gaps, directions, _ = self._capsule_features(points)
        obs = obs.copy()
        obs[18:39] = np.clip(points.ravel() / 2.5, -1, 1)
        obs[39:60] = np.clip(velocity.ravel() / 2.5, -1, 1)
        obs[60:67] = np.clip(gaps / self.capsule_config['distance_scale_m'], -1, 1)
        obs[67:88] = directions.ravel()
        return obs

    def _step_baseline(self, action):
        if self.terminal:
            raise RuntimeError('reset required after terminal transition')
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (6,) or not np.isfinite(action).all() or np.max(abs(action)) > 1:
            raise ValueError('expected six finite normalized actions')
        goal = self.joints + .03 * action.astype(float)
        block = self.controller.advance(action)
        clearance = self.last_endpoint_gap if self.step_count else self.last_clearance
        for count, sample in enumerate(block, 1):
            self.joints = sample[0].copy()
            self._set_robot_configuration(self.joints)
            t = self.human_phase + (self.step_count * TIMESTEPS + count) * DT
            self._set_human_pose(t, self.human_base_position)
            collision = self._is_collision()
            points = self._human_keypoints()
            features = self._capsule_features(points)
            self.last_endpoint_gap = float(features[0].min())
            clearance = min(clearance, self.last_endpoint_gap)
            if collision:
                break
        executed = block[:count]
        self.sample_count += count
        self.peak = np.maximum(self.peak, abs(executed[:, 1:]).max(axis=(0, 2)))
        residual = executed[:, 0] - goal
        self.error_sq += float(np.square(residual).sum())
        self.end_error_sq += float(np.square(residual[-1]).sum())
        if self.trace:
            self.blocks.append(executed.copy())
        self.joint_velocities = sample[1].copy()
        self.step_count += 1
        self.global_step += 1
        self.human_keypoint_velocity = (points - self.previous_human_keypoints) / (count * DT)
        self.previous_human_keypoints = points.copy()
        ee, orientation = self._robot_pose()
        err = float(np.linalg.norm(self.goal_position - ee))
        rot = _quat_error(orientation, self.goal_orientation)
        self.last_clearance = clearance
        timeout = bool(self.step_count >= self.max_episode_steps and not collision and
                       (err > self.position_tolerance or rot > self.orientation_tolerance))
        components, success = self._reward(action, err, rot, collision, timeout=timeout)
        self._write_rewards(components)
        self.previous_position_error = err
        self.previous_orientation_error = rot
        self.previous_action = action.copy()
        self.terminal = bool(collision or success or timeout)
        info = dict(reward_components=components, d_min_m=clearance, collision=collision,
                    success=bool(success), timeout=timeout, position_error_m=err,
                    orientation_error_deg=math.degrees(rot), joint_positions_rad=self.joints.copy(),
                    end_effector_position_m=ee.copy(), human_keypoints_m=points.copy(),
                    step_fraction=count / TIMESTEPS, sweep_samples=count,
                    reference_progress=self.reference_progress)
        info.update(self._capsule_info(features))
        return self.observe(self._build_true_observation(features)), components['total'], bool(
            collision or success), timeout, info
