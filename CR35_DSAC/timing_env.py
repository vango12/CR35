"""Time-parameterize the two fixed CR35 references, with six collision samples per tick."""
from functools import lru_cache
import math

import numpy as np
import pybullet as p

from cr35_env import make_cr35_env, _quat_error
from freeze_dynamic import RUN, read, digest


def load_split(split):
    protocol = read(RUN / "protocol.json")
    path = RUN / (split + ".json")
    if digest(path) != protocol["manifests"][split]["sha256"]:
        raise RuntimeError("Split checksum mismatch: " + split)
    return read(path)


class Timing:
    """A lattice edge is keyed by the complete scene, time and path endpoints."""

    def __init__(self):
        path = RUN / "environment.json"
        protocol = RUN / "protocol.json"
        if not protocol.exists():
            protocol = RUN / "building.json"
        if digest(path) != read(protocol)["environment_sha256"]:
            raise RuntimeError("Frozen configuration has changed")
        self.horizon = int(read(protocol).get("horizon_steps", 0))
        self.preview_ticks = int(read(protocol).get("preview_ticks", 4))
        self.env = e = make_cr35_env(read(path), seed=404)
        self.samples = int(e.config["baseline_motion_samples"])
        self.counts = {h: e.reference_step_count(h) for h in (1, 2)}
        self.cache = {}
        self.paths = {}
        self.static = {}
        self.features = {}
        for h, n in self.counts.items():
            self.paths[h] = np.linspace(e.initial_joints, e.reference_goals[h], n*self.samples + 1)
            assert np.all(np.abs(np.diff(self.paths[h], axis=0)) * self.samples <= e.action_scale)
        # Verify every static state, including non-neighbor self contacts.
        for h, path in self.paths.items():
            for index, q in enumerate(path):
                e._set_robot_configuration(q)
                bad = e._is_collision(include_human=False)
                for hit in p.getClosestPoints(e.robot_id, e.robot_id, 0, physicsClientId=e.client):
                    if hit[4] > hit[3] + 1 and hit[8] <= 0:
                        bad = True
                if bad:
                    raise RuntimeError(f"Static contact on hole{h} at sample {index}")
                if index % self.samples == 0:
                    xyz, quat = e._robot_pose()
                    goal, rot = e.goal_poses[h]
                    self.static[h, index // self.samples] = (
                        float(np.linalg.norm(goal - xyz)), math.degrees(_quat_error(quat, rot)))
        print("Static samples verified", sum(map(len, self.paths.values())), flush=True)

    def reset(self, scenario):
        e = self.env
        self.scene = scenario
        self.hole = scenario["hole"]
        self.n = self.counts[self.hole]
        self.t = self.k = 0
        self.last = 0
        self.cache = self.features.setdefault(scenario["scenario_id"], {})
        e.reset(options={"scenario": scenario, "hole": self.hole})
        self.minimum = e.last_clearance
        self.d = self.minimum
        self.error = self.static[self.hole, 0]
        self.start_collision = e._is_collision()
        self.steps = []
        self.reward = 0.

    def state(self):
        return dict(scene=self.scene, t=self.t, k=self.k, last=self.last, d=self.d,
                    minimum=self.minimum, error=self.error, reward=self.reward,
                    steps=list(self.steps))

    def restore(self, state):
        """Restore the exact discrete timing state after validation-only episodes."""
        e = self.env
        self.scene = state["scene"]
        self.hole = int(self.scene["hole"])
        self.n = self.counts[self.hole]
        self.t, self.k, self.last = state["t"], state["k"], state["last"]
        self.d, self.minimum, self.error = state["d"], state["minimum"], state["error"]
        self.reward, self.steps = state["reward"], list(state["steps"])
        e.reset(options={"scenario": self.scene, "hole": self.hole})
        self.pose(self.t * self.samples, self.k * self.samples)
        e.step_count = self.t
        e.reference_progress = self.k
        e.joints = self.paths[self.hole][self.k * self.samples].copy()
        e.joint_velocities = self.last * (e.reference_goals[self.hole] - e.initial_joints) * e.control_hz / self.n
        e.previous_gate = self.last
        e.last_clearance = self.d
        e.human_keypoint_velocity = np.zeros((7, 3), dtype=np.float32)
        e._set_human_pose(e.human_phase + self.t / e.control_hz, e.human_base_position)
        e.previous_position_error = self.error[0]
        e.previous_orientation_error = math.radians(self.error[1])

    def pose(self, tick, index):
        e = self.env
        e._set_robot_configuration(self.paths[self.hole][index])
        e._set_human_pose(e.human_phase + tick / (self.samples * e.control_hz), e.human_base_position)

    def edge(self, t, k, direction):
        dest = min(self.n, max(0, k + direction))
        key = t, k, dest
        if key not in self.cache:
            e = self.env
            minimum = float("inf")
            for i in range(1, self.samples + 1):
                self.pose(t*self.samples + i, k*self.samples + i*(dest-k))
                minimum = min(minimum, e._clearance())
                # No mutable contact manifold in the dynamic query. Static checks
                # are cached for exactly these same sampled configurations.
                contacts = p.getClosestPoints(e.robot_id, e.human_id, 0, physicsClientId=e.client)
                if any(hit[8] <= 0 for hit in contacts):
                    reason = "arm_human"
                    break
                if e.tool_collision.collisions([e.human_id]):
                    reason = "link7_human"
                    break
            else:
                reason = ""
            self.cache[key] = minimum, reason, i
        return self.cache[key]

    def look(self):
        # Simulator-only preview. The human animation is known for 0.4 s.
        ahead = []
        for i in range(self.preview_ticks):
            ahead.append(self.edge(self.t+i, min(self.n, self.k+i), 1))
        return [*ahead, self.edge(self.t, self.k, 0), self.edge(self.t, self.k, -1)]

    def continuation(self):
        """Check if a first action allows any collision-free sequence over the horizon."""
        end = min(self.t + self.horizon, self.env.max_episode_steps)

        @lru_cache(None)
        def viable(t, k):
            if k == self.n:
                return True
            if self.n - k > self.env.max_episode_steps - t:
                return False
            if t >= end:
                return True
            return any(allowed(t, k, g) for g in (1, 0, -1))

        def allowed(t, k, g):
            next_k = k + g
            if k == self.n and g == 1:
                g = 0
                next_k = k
            return (0 <= next_k <= self.n and t < self.env.max_episode_steps
                    and not self.edge(t, k, g)[1] and viable(t+1, next_k))

        return [float(allowed(self.t, self.k, g)) for g in (1, 0, -1)]

    def observation(self):
        e = self.env
        self.pose(self.t*self.samples, self.k*self.samples)
        e.step_count = self.t
        e.reference_progress = self.k
        e.joints = self.paths[self.hole][self.k*self.samples].copy()
        e.joint_velocities = self.last * (e.reference_goals[self.hole] - e.initial_joints) * e.control_hz / self.n
        e.previous_gate = self.last
        e.last_clearance = self.d
        points = e._human_keypoints()
        e._set_human_pose(e.human_phase + (self.t-1)/e.control_hz, e.human_base_position)
        e.human_keypoint_velocity = (points - e._human_keypoints()) * e.control_hz
        e._set_human_pose(e.human_phase + self.t/e.control_hz, e.human_base_position)
        base = e._observation()
        preview = self.look()
        flags = [float(bool(edge[1])) for edge in preview]
        distances = [min(1., edge[0] / e.d_warn) for edge in preview]
        future = self.continuation() if self.horizon else []
        result = np.asarray([*base, 1 - self.t / e.max_episode_steps, *flags, *distances, *future], np.float32)
        expected = 82 + 2 * (self.preview_ticks - 4) + len(future)
        if result.shape != (expected,) or not np.isfinite(result).all():
            raise ValueError(f"Invalid motion observation shape={result.shape}, expected={expected}")
        return result

    def step(self, direction):
        e = self.env
        if direction not in (-1, 0, 1):
            raise ValueError(direction)
        prev = self.k
        self.d, reason, index = self.edge(self.t, prev, direction)
        self.minimum = min(self.minimum, self.d)
        self.k = min(self.n, max(0, prev + direction))
        self.last = self.k - prev
        self.t += 1
        self.steps.append(self.last)
        if reason:
            self.pose((self.t-1)*self.samples + index, prev*self.samples + index*self.last)
            xyz, quat = e._robot_pose()
            self.error = float(np.linalg.norm(e.goal_position - xyz)), math.degrees(_quat_error(quat, e.goal_orientation))
        else:
            self.error = self.static[self.hole, self.k]
        e.last_clearance = self.d
        terms, success = e._reward(np.zeros(6), self.error[0], math.radians(self.error[1]), bool(reason))
        e.previous_position_error = self.error[0]
        e.previous_orientation_error = math.radians(self.error[1])
        self.reward += terms["total"]
        outcome = reason or ("success" if success else "timeout" if self.t >= e.max_episode_steps else "")
        return outcome, terms

    def close(self):
        self.env.close()


def rule(preview):
    if not any(edge[1] for edge in preview[:4]):
        return 1
    if not preview[4][1]:
        return 0
    return -1 if not preview[5][1] else 0


def find_path(sim):
    """Independent time-expanded search. All edges check motion and waiting."""
    @lru_cache(None)
    def visit(t, k):
        if k == sim.n:
            return ()
        if t + sim.n - k > sim.env.max_episode_steps:
            return None
        for direction in (1, 0, -1):
            if k == 0 and direction == -1:
                continue
            if sim.edge(t, k, direction)[1]:
                continue
            suffix = visit(t + 1, k + direction)
            if suffix is not None:
                return (direction,) + suffix
        return None
    return visit(0, 0)
