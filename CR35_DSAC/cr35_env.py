"""CR35-35/2.2C DSAC Gym environment.

The base environment supports joint deltas and reference-relative commands.
The time-planning experiment wraps its geometry in timing_env.Timing.
Human observations use seven simulated keypoints.
"""

from pathlib import Path
import re
import math
import shutil
import tempfile
import xml.etree.ElementTree as ET
import numpy as np
import pybullet as p
import pybullet_data

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError:
    try:
        import gym
        from gym import spaces
    except ImportError:
        class _Box:
            def __init__(self, low, high, shape, dtype=np.float32):
                self.low = np.full(shape, low, dtype=dtype)
                self.high = np.full(shape, high, dtype=dtype)
                self.shape = shape
                self.dtype = dtype

            def sample(self):
                return np.random.uniform(self.low, self.high).astype(self.dtype)

        class _Spaces:
            Box = _Box

        class _Gym:
            class Env:
                pass

        gym = _Gym()
        spaces = _Spaces()

JOINT_LIMIT_RAD = np.deg2rad(np.array([360, 360, 168, 360, 360, 360], dtype=np.float32))
JOINT_MAX_SPEED_RAD_S = np.deg2rad(np.array([163, 163, 135, 155, 199, 228], dtype=np.float32))


# Local URDF link frames, millimetres: (Ax, Ay, Az, Bx, By, Bz, radius).
# Fitted to the copied CR35 collision STLs. These primitives only supply features.
ROBOT_CAPSULES_MM = {
    "link1": [
        (0, 0, 0, 0, 0, 257, 154),
        (0, -148, 257, 0, 90, 257, 155),
        (0, 81, 125, 0, 86, 260, 149),
    ],
    "link2": [
        (0, 0, -137, 0, -1050, -117, 138),
        (0, 0, -262, 0, 0, 0, 147),
        (0, 72, -228, 0, 72, -52, 148),
        (0, -1050, -211, 0, -1050, -5, 109),
        (0, -61, -151, 0, -224, -151, 141),
    ],
    "link3": [
        (0, 0, -226, 0, 0, 0, 110),
        (0, 0, -153, 0, 264, -153, 112),
        (0, 39, -50, 0, 39, -200, 113),
    ],
    "link4": [
        (0, 0, 0, 0, 0, 345, 93),
        (0, 0, 340, 0, 0, 785, 86),
        (0, -5, 785, 0, 104, 785, 78),
        (0, 30, 700, 0, 49, 783, 79),
    ],
    "limk5": [
        (0, 0, -126, 0, 0, 0, 76),
        (0, -90, -75, 0, 66, -75, 75),
    ],
    "link6": [
        (0, 0, -52, 0, 0, 0, 61),
        (0, 11, -26, 0, 11, -26, 59),
    ],
    "link7": [
        (0, 0, 0, 0, 0, -710, 30),
        (0, 0, -710, 0, 0, -830, 16),
        (0, 0, -825, 70, 0, -888, 20),
        (-12, -45, -100, -12, -45, -706, 65),
        (0, -90, -160, 0, -90, -562, 68),
        (0, -85, -412, 0, -248, -412, 66),
        (0, -142, -346, 0, -246, -346, 103),
        (-90, -75, -290, -90, -269, -290, 77),
        (0, -110, -270, 0, -292, -270, 97),
        (0, -45, -272, 0, -45, -385, 90),
        (-32, -38, -112, -32, -38, -616, 73),
        (0, 0, -110, 0, -90, -120, 47),
    ],
    "base_link": [
        (0, 0, 55, 0, 0, 80, 208),
        (-140, 0, 57, -260, 0, 57, 105),
        (-270, 10, 62, -380, 0, 60, 81),
        (-380, 0, 60, -380, -186, 60, 49),
        (-370, 5, 58, -515, 136, 58, 42),
        (-515, 136, 58, -528, 264, 58, 30),
    ],
}
CAPSULE_GROUPS = (("base_link", "link1"), ("link2",), ("link3",), ("link4",),
                  ("limk5",), ("link6",), ("link7",))
HUMAN_PARTS = ("left_upper_arm", "left_forearm", "right_upper_arm", "right_forearm",
               "torso", "head")


def human_capsules(keypoints, dimensions):
    """World coordinates in metres. Head is a capsule with a zero-length axis."""
    points = np.asarray(keypoints, dtype=float)
    if points.shape != (7, 3) or not np.isfinite(points).all():
        raise ValueError("Expected seven finite XYZ human keypoints")
    head, ls, rs, le, re, lh, rh = points
    shoulders = (ls + rs) / 2
    # Use the observed head-to-shoulder axis to follow moderate torso pitch.
    # A vertical fallback handles degenerate or nearly coincident keypoints.
    torso_axis = shoulders - head
    torso_norm = float(np.linalg.norm(torso_axis))
    if torso_norm < 1e-6:
        torso_axis = np.array([0.0, 0.0, -1.0])
    else:
        torso_axis = torso_axis / torso_norm
    bottom = shoulders + dimensions["torso_length_m"] * torso_axis
    upper = dimensions["upper_arm_radius_m"]
    forearm = dimensions["forearm_radius_m"]
    return (np.array([ls, le, rs, re, shoulders, head]),
            np.array([le, lh, re, rh, bottom, head]),
            np.array([upper, forearm, upper, forearm, dimensions["torso_radius_m"],
                      dimensions["head_radius_m"]]))


def closest_axis_vectors(a, b, c, d):
    """Closest vector from AB to CD for each broadcast pair of finite segments."""
    a, b, c, d = (np.asarray(point, dtype=float) for point in (a, b, c, d))
    u, v, w = b - a, d - c, a - c
    uu = np.sum(u * u, axis=-1)
    vv = np.sum(v * v, axis=-1)
    uv = np.sum(u * v, axis=-1)
    uw = np.sum(u * w, axis=-1)
    vw = np.sum(v * w, axis=-1)
    # Minimize on the parameter square. Clamp the optimum on the infinite
    # lines, then reproject onto AB if the closest point on CD is an endpoint.
    normal = np.cross(u, v)
    determinant = np.sum(normal * normal, axis=-1)
    numerator = np.sum(np.cross(v, w) * normal, axis=-1)
    s = np.divide(numerator, determinant, out=np.zeros_like(uv),
                  where=determinant > 1e-24 * uu * vv)
    s = np.clip(s, 0., 1.)
    t = np.divide(uv * s + vw, vv, out=np.zeros_like(uv), where=vv > 0)
    t = np.clip(t, 0., 1.)
    s = np.divide(uv * t - uw, uu, out=np.zeros_like(uv), where=uu > 0)
    s = np.clip(s, 0., 1.)
    return t[..., None] * v - w - s[..., None] * u


def capsule_features(robot, human, group_starts):
    """One signed gap and world-frame direction per contiguous robot group."""
    a, b, robot_radii = robot
    c, d, human_radii = human
    offsets = closest_axis_vectors(a[:, None], b[:, None], c[None, :], d[None, :])
    lengths = np.linalg.norm(offsets, axis=-1)
    gaps = lengths - robot_radii[:, None] - human_radii[None, :]
    # Select by surface gap, since different primitives have different radii.
    nearest = []
    for first, stop in zip(group_starts, group_starts[1:]):
        nearest.append(first * len(c) + np.argmin(gaps[first:stop]))
    rows, cols = np.unravel_index(nearest, gaps.shape)
    axes = offsets[rows, cols]
    norms = lengths[rows, cols, None]
    # Intersecting axes have no unique normal. Use zero, never a NaN.
    directions = np.divide(axes, norms, out=np.zeros_like(axes), where=norms > 1e-10)
    return gaps[rows, cols], directions, cols


def _quat_error(current, target):
    dot = abs(float(np.dot(np.asarray(current), np.asarray(target))))
    return 2.0 * math.acos(min(1.0, dot))


def _orientation_vector(current, target):
    relative = p.multiplyTransforms(
        [0, 0, 0], p.invertTransform([0, 0, 0], current)[1],
        [0, 0, 0], target)[1]
    relative = np.asarray(relative, dtype=np.float64)
    if relative[3] < 0:
        relative = -relative
    xyz = relative[:3]
    norm = float(np.linalg.norm(xyz))
    if norm < 1e-9:
        return np.zeros(3, dtype=np.float32)
    angle = 2.0 * math.atan2(norm, abs(float(relative[3])))
    return (xyz / norm * angle).astype(np.float32)


def _quaternion_from_axes(x_axis, y_axis, z_axis):
    """Build a quaternion from the workcell hole's orthonormal frame."""
    matrix = np.column_stack((x_axis, y_axis, z_axis))
    return _matrix_quaternion(matrix)


def _matrix_quaternion(matrix):
    """Convert a 3x3 rotation matrix to PyBullet's [x, y, z, w] quaternion."""
    m = np.asarray(matrix, dtype=np.float64)
    trace = float(np.trace(m))
    if trace > 0.0:
        scale = math.sqrt(trace + 1.0) * 2.0
        quat = [(m[2, 1] - m[1, 2]) / scale,
                (m[0, 2] - m[2, 0]) / scale,
                (m[1, 0] - m[0, 1]) / scale,
                0.25 * scale]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        scale = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        quat = [0.25 * scale, (m[0, 1] + m[1, 0]) / scale,
                (m[0, 2] + m[2, 0]) / scale, (m[2, 1] - m[1, 2]) / scale]
    elif m[1, 1] > m[2, 2]:
        scale = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        quat = [(m[0, 1] + m[1, 0]) / scale, 0.25 * scale,
                (m[1, 2] + m[2, 1]) / scale, (m[0, 2] - m[2, 0]) / scale]
    else:
        scale = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        quat = [(m[0, 2] + m[2, 0]) / scale,
                (m[1, 2] + m[2, 1]) / scale, 0.25 * scale,
                (m[1, 0] - m[0, 1]) / scale]
    norm = math.sqrt(sum(value * value for value in quat))
    return [value / norm for value in quat]


class CR35DynamicAvoidanceEnv(gym.Env):
    """CR35 PyBullet task with a seven-keypoint simulated human."""

    metadata = {"render_modes": ["human"]}

    def __init__(self, config=None, render=False, summary_writer=None, seed=None):
        # Keep the simulator rate higher than the policy rate. One policy action
        # is held for control_steps physics updates before the next action.
        self.config = config or {}
        self.render = render
        self.summary_writer = summary_writer
        self.rng = np.random.default_rng(seed)
        self.control_hz = int(self.config.get("control_hz", 10))
        self.sim_hz = int(self.config.get("sim_hz", 240))
        self.control_steps = max(1, self.sim_hz // self.control_hz)
        self.max_episode_steps = int(self.config.get("max_episode_steps", 160))
        self.action_scale = np.asarray(self.config.get("action_scale_rad", [0.03] * 6), dtype=np.float32)
        self.simple_baseline = bool(self.config.get("simple_baseline", False))
        self.residual_scale = float(self.config.get("baseline_residual_scale_rad", 0.0))
        self.progress_control = bool(self.config.get("baseline_progress_control", False))
        self.human_velocity_observation = bool(self.config.get("human_velocity_observation", False))
        # Configurations saved by earlier experiments keep their original point features.
        self.capsule_config = self.config.get("capsule_distance")
        if self.capsule_config is not None:
            if not (self.simple_baseline and self.human_velocity_observation
                    and not self.progress_control and self.residual_scale == 0):
                raise ValueError("Capsule observations require the six-axis joint_delta configuration")
            for name in ("torso_length_m", "torso_radius_m", "upper_arm_radius_m",
                         "forearm_radius_m", "head_radius_m", "distance_scale_m"):
                value = self.capsule_config[name]
                if not math.isfinite(value) or value <= 0:
                    raise ValueError(f"Invalid capsule parameter {name}")
        self.action_dimension = 7 if self.simple_baseline and self.residual_scale and self.progress_control else 6
        action_low = np.full(self.action_dimension, -1.0, dtype=np.float32)
        action_high = np.ones(self.action_dimension, dtype=np.float32)
        self.action_space = spaces.Box(action_low, action_high, shape=(self.action_dimension,), dtype=np.float32)
        # Capsule mode derives its 95-value feature count below. The legacy
        # temporal mode keeps its separate 76-value observation.
        self.base_observation_dimension = 47
        self.observation_dimension = (
            47 + (21 if self.human_velocity_observation else 0)
            + (1 if self.simple_baseline and self.progress_control else 0)
            if self.simple_baseline else 76)
        if self.capsule_config is not None:
            # Replace the scalar point distance with seven gaps and seven XYZ vectors.
            self.observation_dimension += 7 + 7 * 3 - 1
            if self.config.get("observation_dimension", 95) != self.observation_dimension:
                raise ValueError("Expected a 95-dimensional capsule observation")
        self.observation_space = spaces.Box(-1.0, 1.0,
                                            shape=(self.observation_dimension,),
                                            dtype=np.float32)
        self.d_warn = float(self.config.get("d_warn_m", 0.5))
        self.d_safe = float(self.config.get("d_safe_m", 0.2))
        self.fixed_safe_penalty = float(self.config.get("fixed_safe_penalty", 100.0))
        self.progress_weight = float(self.config.get("progress_reward_weight", 10.0))
        self.orientation_weight = float(self.config.get("orientation_reward_weight", 4.0))
        self.orientation_progress_scale = float(self.config.get("orientation_progress_scale_m_per_rad", 1.0))
        self.action_weight = float(self.config.get("action_penalty_weight", 0.02))
        self.smooth_weight = float(self.config.get("smooth_penalty_weight", 0.05))
        self.distance_weight = float(self.config.get("distance_penalty_weight", 20.0))
        self.collision_penalty = float(self.config.get("collision_penalty", 300.0))
        self.goal_reward = float(self.config.get("goal_reward", 80.0))
        self.time_penalty = float(self.config.get("time_penalty", 0.05))
        self.timeout_penalty = float(self.config.get("timeout_penalty", 50.0))
        self.position_tolerance = float(self.config.get("position_tolerance_m", 0.05))
        self.orientation_tolerance = math.radians(float(self.config.get("orientation_tolerance_deg", 2.0)))
        self.observation_delay_choices = np.asarray(
            self.config.get("observation_delay_steps", [0, 1, 2]), dtype=np.int32).reshape(-1)
        self.action_delay_choices = np.asarray(
            self.config.get("action_delay_steps", [0, 1]), dtype=np.int32).reshape(-1)
        if self.observation_delay_choices.size == 0 or self.action_delay_choices.size == 0:
            raise ValueError("delay choices must contain at least one value")
        self.joint_position_noise_std = 0.0
        self.joint_velocity_noise_std = 0.0
        self.ee_position_noise_std = 0.0
        self.ee_orientation_noise_std_rad = 0.0
        self.human_keypoint_noise_std = 0.0
        self.human_outlier_probability = 0.0
        self.human_outlier_offset_std = 0.0
        self.clearance_noise_std = 0.0
        self.joint_bias = np.zeros(6, dtype=np.float32)
        self.human_bias = np.zeros((7, 3), dtype=np.float32)
        self.human_delta_scale = float(self.config.get("human_delta_scale_m", 0.5)) / 2.5
        self.controller_alpha = 1.0
        self.command_position = np.zeros(6, dtype=np.float32)
        self.client = p.connect(p.GUI if render else p.DIRECT)
        # PyBullet on Windows cannot reliably resolve Chinese package paths.
        # All scene URDFs are copied to this ASCII temporary directory.
        self.scene_temp_dir = Path(tempfile.mkdtemp(prefix="cr35_scene_"))
        p.setAdditionalSearchPath(pybullet_data.getDataPath(), physicsClientId=self.client)
        p.setGravity(0, 0, 0, physicsClientId=self.client)
        p.setTimeStep(1.0 / self.sim_hz, physicsClientId=self.client)
        self.robot_id = self._load_robot()
        self.robot_joint_indices = [
            i for i in range(p.getNumJoints(self.robot_id, physicsClientId=self.client))
            if p.getJointInfo(self.robot_id, i, physicsClientId=self.client)[2] != p.JOINT_FIXED]
        self.end_link = next(
            i for i in range(p.getNumJoints(self.robot_id, physicsClientId=self.client))
            if p.getJointInfo(self.robot_id, i, physicsClientId=self.client)[12].decode() == "link7")
        self.link7_concave_id = getattr(self, "_link7_concave_id", None)
        if self.link7_concave_id is not None:
            self._sync_link7_concave()
        if len(self.robot_joint_indices) != 6:
            raise RuntimeError("CR35 URDF must expose six actuated joints")
        self.lower_limits = -JOINT_LIMIT_RAD.copy()
        self.upper_limits = JOINT_LIMIT_RAD.copy()
        self.human_id = self._load_human()
        self.human_links = self._resolve_human_links()
        self.human_joint_indices = self._resolve_human_joints()
        if self.capsule_config is not None:
            self._init_capsules()
        self.scene_ids = self._load_scene()
        self.hole_links = self._resolve_hole_links()
        self.tool_collision = None
        if self.config.get("link7_collision_backend") == "fcl":
            from tool_collision import ToolCollision
            self.tool_collision = ToolCollision(
                self, Path(__file__).resolve().parent / "CR35" / "meshes" / "link7.STL")
        self.initial_joints = np.array([0.066, -0.331, -2.344, 1.785, 0.264, -0.066])
        self.reference_goals = {}
        self.human_keypoint_velocity = np.zeros((7, 3), dtype=np.float32)
        self.previous_human_keypoints = None
        if self.simple_baseline:
            self.goal_poses = {hole: self._hole_goal(hole) for hole in self.hole_links}
            urdf_limits = np.asarray([p.getJointInfo(self.robot_id, i, physicsClientId=self.client)[8:10]
                                      for i in self.robot_joint_indices])
            self.lower_limits = np.maximum(self.lower_limits, urdf_limits[:, 0])
            self.upper_limits = np.minimum(self.upper_limits, urdf_limits[:, 1])
            self.joints = self.initial_joints.copy()
            self.joint_velocities = np.zeros(6)
        self.previous_action = np.zeros(6, dtype=np.float32)
        self.previous_gate = 0.0
        self.older_action = np.zeros(6, dtype=np.float32)
        self.applied_action = np.zeros(6, dtype=np.float32)
        self.observation_buffer = []
        self.last_observed_human = np.zeros((7, 3), dtype=np.float32)
        self.action_buffer = []
        self.global_step = 0
        if self.simple_baseline and self.residual_scale:
            for hole, pose in self.goal_poses.items():
                self._set_robot_configuration(self.initial_joints)
                goal = self._goal_ik(*pose, self.initial_joints)
                if goal is None:
                    raise RuntimeError(f"No reference IK for hole{hole}")
                self.reference_goals[hole] = goal

    def _load_robot(self):
        # Rewrite package:// mesh URIs into absolute local paths for Windows.
        source = Path(__file__).resolve().parent / "CR35" / "urdf" / "CR35.urdf"
        text = source.read_text(encoding="utf-8")
        text = text.replace("package://CR35/meshes/", (source.parent.parent / "meshes").as_posix() + "/")
        # PyBullet's URDF importer creates a convex collision representation
        # for a mesh attached to an articulated body.  Keep link7 visual-only
        # in the robot body and add its exact STL as a separate static concave
        # trimesh below.  The separate body is synchronized with link7 after
        # every joint reset, so collision queries use the recessed tool shape.
        self._link7_concave_id = None
        if self.config.get("link7_concave_collision", False):
            model = ET.fromstring(text)
            link7 = model.find("./link[@name='link7']")
            collisions = [] if link7 is None else link7.findall("collision")
            if not collisions or any(item.find("geometry/mesh") is None for item in collisions):
                raise ValueError("link7 must define a mesh collision shape")
            for item in collisions:
                link7.remove(item)
            text = ET.tostring(model, encoding="unicode")
        runtime = self.scene_temp_dir / "_CR35_runtime.urdf"
        runtime.write_text(text, encoding="utf-8")
        # 新实验只排除直接装配相邻件，保留串联机构全部非相邻自碰撞对。
        exclusion = (p.URDF_USE_SELF_COLLISION_EXCLUDE_PARENT
                     if self.config.get("all_nonadjacent_pairs") else
                     p.URDF_USE_SELF_COLLISION_EXCLUDE_ALL_PARENTS)
        robot_id = p.loadURDF(str(runtime), useFixedBase=True,
                          flags=p.URDF_USE_SELF_COLLISION | exclusion,
                          physicsClientId=self.client)
        if (self.config.get("link7_concave_collision", False)
                and self.config.get("link7_collision_backend") != "fcl"):
            mesh_path = source.parent.parent / "meshes" / "link7.STL"
            if not mesh_path.exists():
                raise FileNotFoundError(f"link7 collision mesh not found: {mesh_path}")
            force_concave = getattr(p, "GEOM_FORCE_CONCAVE_TRIMESH", None)
            if force_concave is None:
                raise RuntimeError("This PyBullet build has no GEOM_FORCE_CONCAVE_TRIMESH support")
            shape = p.createCollisionShape(
                p.GEOM_MESH, fileName=str(mesh_path), flags=force_concave,
                physicsClientId=self.client)
            self._link7_concave_id = p.createMultiBody(
                baseMass=0, baseCollisionShapeIndex=shape, baseVisualShapeIndex=-1,
                physicsClientId=self.client)
        return robot_id

    def _sync_link7_concave(self):
        """Place the static exact-mesh collision body on the link7 frame."""
        if self.link7_concave_id is None:
            return
        state = p.getLinkState(self.robot_id, self.end_link,
                               computeForwardKinematics=True, physicsClientId=self.client)
        p.resetBasePositionAndOrientation(
            self.link7_concave_id, state[4], state[5], physicsClientId=self.client)

    def _load_human(self):
        # The human URDF is only the training-time source of seven keypoints.
        path = Path(self.config.get("human_urdf", "D:/code/DSAC-v2/urdf/humanoid.urdf"))
        return p.loadURDF(str(path), [1.0, 0.8, 1.25], p.getQuaternionFromEuler([0, 0, -math.pi / 2]),
                          useFixedBase=True, physicsClientId=self.client)

    def _load_scene_model(self, name, position, orientation=None):
        """Copy one ROS-package URDF to an absolute-mesh runtime URDF."""
        model_root = Path(self.config.get("model_root", ""))
        model_dir = model_root / name
        urdf_files = list((model_dir / "urdf").glob("*.urdf"))
        if not urdf_files:
            raise FileNotFoundError(f"scene URDF not found for {name}: {model_dir}")
        source = urdf_files[0]
        ascii_model_dir = self.scene_temp_dir / name
        shutil.copytree(model_dir / "meshes", ascii_model_dir / "meshes")
        ascii_model_dir.mkdir(exist_ok=True)
        # copytree above creates the directory, so keep the following path local
        ascii_source = ascii_model_dir / "source.urdf"
        shutil.copy2(source, ascii_source)
        text = ascii_source.read_text(encoding="utf-8")
        text = re.sub(r"package://[^/]+/meshes/", "meshes/", text)
        runtime = ascii_model_dir / f"{name}.urdf"
        runtime.write_text(text, encoding="utf-8")
        return p.loadURDF(str(runtime), position, orientation or [0, 0, 0, 1],
                          useFixedBase=True, physicsClientId=self.client)

    def _load_scene(self):
        """Load the workcell URDFs and the five rectangular obstacles."""
        if not self.config.get("load_scene_urdfs", True):
            return {"urdfs": [], "boxes": []}
        ids = {"urdfs": [], "boxes": []}
        # Visual-only floor establishes the workcell reference plane without
        # changing contact dynamics or the robot's collision geometry.
        floor_visual = p.createVisualShape(
            p.GEOM_BOX, halfExtents=[4.0, 4.0, 0.02],
            rgbaColor=[0.30, 0.34, 0.38, 1.0], physicsClientId=self.client)
        ids["floor"] = p.createMultiBody(
            0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=floor_visual,
            basePosition=[0.4, -0.2, -0.05], physicsClientId=self.client)
        root = Path(self.config.get("model_root", ""))
        if not root.exists():
            raise FileNotFoundError(f"model_root not found: {root}")
        ids["equipment"] = self._load_scene_model("equipment", [1.630, 0, 0.02])
        ids["m6"] = self._load_scene_model("M6", [0, 0, 0])
        # M6 is attached to the equipment slewing link. PyBullet reports link
        # frame and inertial/COM frame separately, so transform M6's local
        # inertial frame exactly as in the source workcell script.
        slew = next((i for i in range(p.getNumJoints(ids["equipment"], physicsClientId=self.client))
                     if p.getJointInfo(ids["equipment"], i, physicsClientId=self.client)[12].decode() == "slewing_Link"), None)
        if slew is None:
            raise RuntimeError("equipment URDF has no slewing_Link link")
        state = p.getLinkState(ids["equipment"], slew, computeForwardKinematics=True, physicsClientId=self.client)
        m6_local_inertial = p.getDynamicsInfo(ids["m6"], -1, physicsClientId=self.client)[3:5]
        m6_world_com = p.multiplyTransforms(state[4], state[5],
                                            m6_local_inertial[0], m6_local_inertial[1])
        p.resetBasePositionAndOrientation(ids["m6"], m6_world_com[0], m6_world_com[1],
                                          physicsClientId=self.client)
        ids["m6_16"] = self._load_scene_model("M6_16_JLT", [0.125, -0.78515, 0.718])
        ids["m8"] = self._load_scene_model("M8_32_JLT", [0.675, -0.78515, 0.718])
        ids["urdfs"] = [ids["equipment"], ids["m6"], ids["m6_16"], ids["m8"]]
        # The requested training cell uses only CR35-35. Do not load a second
        # robot model into the simulation scene.
        if self.config.get("load_cr45_static", False) and (root / "CR45_M5").exists():
            ids["cr45"] = self._load_scene_model("CR45_M5", [2.2, -0.8, 0.46], p.getQuaternionFromEuler([0, 0, math.pi / 2]))
            ids["urdfs"].append(ids["cr45"])
        boxes = [
            ([-0.431, -0.831, 0.378 / 2], [0.325, 0.408, 0.385], [0.8, 0.25, 0.18, 1]),
            ([0.315, -1.364, 0.350], [1.05, 0.42, 0.7], [0.18, 0.45, 0.82, 1]),
            ([1.866, -1.372, 0.378 / 2], [0.408, 0.325, 0.385], [0.2, 0.65, 0.35, 1]),
            ([0.125, -0.78515, 0.718 / 2], [0.10, 0.20, 0.718], [0.85, 0.65, 0.12, 1]),
            ([0.675, -0.78515, 0.718 / 2], [0.10, 0.20, 0.718], [0.85, 0.65, 0.12, 1]),
        ]
        for position, dimensions, color in boxes:
            half = [value / 2 for value in dimensions]
            collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half, physicsClientId=self.client)
            visual = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color, physicsClientId=self.client)
            ids["boxes"].append(p.createMultiBody(0, collision, visual, position, physicsClientId=self.client))
        return ids

    def _resolve_hole_links(self):
        m6_id = self.scene_ids.get("m6")
        if m6_id is None:
            return {}
        return {hole: next(i for i in range(p.getNumJoints(m6_id, physicsClientId=self.client))
                           if p.getJointInfo(m6_id, i, physicsClientId=self.client)[12].decode() == f"hole{hole}")
                for hole in self.config.get("goal_holes", [1, 2, 3])}

    def _select_random_hole_goal(self):
        hole = int(self.rng.choice(list(self.hole_links.keys())))
        return hole, *self._hole_goal(hole)

    def _hole_goal(self, hole):
        state = p.getLinkState(self.scene_ids["m6"], self.hole_links[hole],
                               computeForwardKinematics=True, physicsClientId=self.client)
        rotation = np.asarray(p.getMatrixFromQuaternion(state[5]), dtype=np.float32).reshape(3, 3)
        # Local +X of the hole frame points into the workpiece. The target
        # lies on the outward extension of that axis.
        hole_normal = rotation[:, 0]
        origin = np.asarray(state[4], dtype=np.float32)
        reference_x = np.asarray([1.0, 0.0, 0.0], dtype=np.float32)
        y_axis = reference_x - float(np.dot(reference_x, hole_normal)) * hole_normal
        y_axis /= max(float(np.linalg.norm(y_axis)), 1e-8)
        x_axis = np.cross(y_axis, hole_normal)
        roll = math.radians(-5.0) if hole == 2 else 0.0
        rolled_y = y_axis * math.cos(roll) + x_axis * math.sin(roll)
        rolled_y /= max(float(np.linalg.norm(rolled_y)), 1e-8)
        rolled_x = np.cross(rolled_y, hole_normal)
        orientation = _quaternion_from_axes(rolled_x, rolled_y, hole_normal)
        offset_m = float(self.config.get("goal_approach_distance_m", 0.005))
        target_position = origin - offset_m * hole_normal
        return target_position, orientation

    def _resolve_human_links(self):
        found = {}
        for index in range(p.getNumJoints(self.human_id, physicsClientId=self.client)):
            joint_info = p.getJointInfo(self.human_id, index, physicsClientId=self.client)
            joint_name = joint_info[1].decode()
            link_name = joint_info[12].decode()
            if joint_name in ("left_shoulder1", "right_shoulder1",
                              "left_elbow", "right_elbow"):
                found[joint_name] = index
            if link_name in ("left_lower_arm", "right_lower_arm"):
                found[link_name] = index
        keys = ("left_shoulder1", "right_shoulder1", "left_elbow", "right_elbow",
                "left_lower_arm", "right_lower_arm")
        for key in keys:
            if key not in found:
                raise RuntimeError(f"missing human link: {key}")
        return found

    def _resolve_human_joints(self):
        """Resolve torso, shoulder, and elbow joints used for motion playback."""
        required = ("abdomen_z", "abdomen_y", "abdomen_x",
                    "left_shoulder1", "left_shoulder2", "left_elbow",
                    "right_shoulder1", "right_shoulder2", "right_elbow")
        joints = {}
        for index in range(p.getNumJoints(self.human_id, physicsClientId=self.client)):
            name = p.getJointInfo(self.human_id, index, physicsClientId=self.client)[1].decode()
            if name in required:
                joints[name] = index
        missing = [name for name in required if name not in joints]
        if missing:
            raise RuntimeError(f"human URDF is missing animation joints: {missing}")
        return joints

    def _set_robot_configuration(self, positions):
        for joint, value in zip(self.robot_joint_indices, positions):
            p.resetJointState(self.robot_id, joint, float(value), targetVelocity=0.0,
                              physicsClientId=self.client)
        self._sync_link7_concave()

    def _set_human_pose(self, phase, base_position):
        """Animate the humanoid torso and arms with smooth periodic motions."""
        period = max(float(self.config.get("human_animation_period_s", 3.5)), 0.5)
        angle = 2.0 * math.pi * float(phase) / period
        values = {
            "abdomen_z": 0.20 * math.sin(angle),
            "abdomen_y": 0.08 * math.sin(angle + 0.7),
            "abdomen_x": 0.05 * math.sin(angle + 1.2),
            "left_shoulder1": 0.45 + 0.50 * math.sin(angle),
            "left_shoulder2": 0.15 + 0.35 * math.sin(angle + 0.4),
            "left_elbow": -0.45 - 0.45 * (0.5 + 0.5 * math.sin(angle + 1.0)),
            "right_shoulder1": -0.45 - 0.50 * math.sin(angle + 0.9),
            "right_shoulder2": -0.15 - 0.35 * math.sin(angle + 1.3),
            "right_elbow": 0.45 + 0.45 * (0.5 + 0.5 * math.sin(angle + 1.8)),
        }
        # Static profiles are useful for testing scenes that require a spatial
        # detour. Dynamic profiles scale around the URDF's neutral pose.
        neutral = {
            "abdomen_z": 0.0, "abdomen_y": 0.0, "abdomen_x": 0.0,
            "left_shoulder1": 0.45, "left_shoulder2": 0.15, "left_elbow": -0.675,
            "right_shoulder1": -0.45, "right_shoulder2": -0.15, "right_elbow": 0.675,
        }
        joint_scale = float(getattr(self, "human_joint_motion_scale", 1.0))
        values = {name: neutral[name] + joint_scale * (value - neutral[name])
                  for name, value in values.items()}
        for name, value in values.items():
            p.resetJointState(self.human_id, self.human_joint_indices[name], value,
                              targetVelocity=0.0, physicsClientId=self.client)
        sway = float(self.config.get("human_base_sway_m", 0.08))
        if self.simple_baseline:
            # Replay a deterministic base trajectory contained in the workcell.
            amplitude = float(getattr(self, "human_motion_amplitude", sway))
            axis = np.asarray(getattr(self, "human_motion_axis", [1, 0, 0]), dtype=float)
            period = float(getattr(self, "human_motion_period", period))
            motion_angle = 2 * math.pi * float(phase) / period
            motion_kind = getattr(self, "human_motion_kind", "sinusoidal")
            if motion_kind == "approach_hold_leave":
                cycle_time = float(phase) % period
                approach_time = 0.30 * period
                hold_time = 0.40 * period
                leave_time = period - approach_time - hold_time
                if cycle_time < approach_time:
                    progress = 0.5 * (1.0 - math.cos(math.pi * cycle_time / approach_time))
                elif cycle_time < approach_time + hold_time:
                    progress = 1.0
                else:
                    leave_time_now = cycle_time - approach_time - hold_time
                    progress = 0.5 * (1.0 + math.cos(math.pi * leave_time_now / leave_time))
                offset = amplitude * progress
            elif motion_kind == "sinusoidal":
                offset = amplitude * math.sin(motion_angle)
            elif motion_kind == "stationary":
                offset = 0.0
            else:
                raise ValueError(f"Unknown human base motion kind: {motion_kind}")
            position = np.asarray(base_position) + offset * axis
            orientation = p.getQuaternionFromEuler([0, 0, self.human_base_yaw])
            p.resetBasePositionAndOrientation(self.human_id, position, orientation,
                                              physicsClientId=self.client)
            return
        moving_base = [base_position[0] + sway * math.sin(angle),
                       base_position[1] + 0.5 * sway * math.sin(0.7 * angle),
                       base_position[2]]
        orientation = p.getQuaternionFromEuler([0.0, 0.0, self.human_base_yaw])
        p.resetBasePositionAndOrientation(self.human_id, moving_base, orientation,
                                           physicsClientId=self.client)

    def _sample_human_base_for_goal(self, goal_position):
        """Sample the human base inside the user-specified motion region."""
        del goal_position  # The requested human region is independent of hole choice.
        lower = np.asarray(self.config.get(
            "human_motion_region_low", [0.80, -0.95, 1.00]), dtype=np.float32)
        upper = np.asarray(self.config.get(
            "human_motion_region_high", [1.30, -0.35, 1.25]), dtype=np.float32)
        return self.rng.uniform(lower, upper).astype(np.float32)

    def _goal_ik(self, position, orientation, seed):
        solution = p.calculateInverseKinematics(
            self.robot_id, self.end_link, np.asarray(position).tolist(), orientation,
            lowerLimits=self.lower_limits.tolist(), upperLimits=self.upper_limits.tolist(),
            jointRanges=(self.upper_limits - self.lower_limits).tolist(),
            restPoses=np.asarray(seed, dtype=float).tolist(), jointDamping=[0.03] * 6,
            maxNumIterations=800, residualThreshold=1e-4, physicsClientId=self.client)
        joints = np.asarray(solution[:6], dtype=np.float32)
        if joints.shape != (6,) or not np.isfinite(joints).all():
            return None
        if np.any(joints < self.lower_limits) or np.any(joints > self.upper_limits):
            return None
        self._set_robot_configuration(joints)
        ee_position, ee_orientation = self._robot_pose()
        if (np.linalg.norm(ee_position - position) > 0.015 or
                _quat_error(ee_orientation, orientation) > math.radians(5.0)):
            return None
        return joints

    def _configuration_clear(self, positions):
        self._set_robot_configuration(positions)
        return not self._is_collision()

    def _static_path_clear(self, start, goal):
        samples = max(2, int(self.config.get("path_check_samples", 12)))
        for index in range(1, samples + 1):
            alpha = index / samples
            if not self._configuration_clear(start + alpha * (goal - start)):
                return False
        return True

    def _dynamic_path_clear(self, start, goal, human_base, human_phase):
        path_samples = max(2, int(self.config.get("path_check_samples", 12)))
        minimum = float(self.config.get("human_min_clearance_m", self.d_safe))
        period = float(self.config.get("human_animation_period_s", 3.5))
        path_duration = float(self.config.get("feasibility_path_duration_s", 2.0))
        # A route is feasible when a complete traversal can fit into at least
        # one sampled time window. This permits waiting for a moving person to
        # clear the route instead of demanding safety at every phase forever.
        start_offsets = [0.0, 0.2 * period, 0.4 * period, 0.6 * period, 0.8 * period]
        for start_offset in start_offsets:
            route_clear = True
            for path_index in range(path_samples + 1):
                alpha = path_index / path_samples
                joints = start + alpha * (goal - start)
                phase = human_phase + start_offset + alpha * path_duration
                self._set_robot_configuration(joints)
                self._set_human_pose(phase, human_base)
                if not self._configuration_clear(joints) or self._clearance() < minimum:
                    route_clear = False
                    break
            if route_clear:
                return True
        return False

    def _init_capsules(self):
        """Prepare link-local primitives once. The base shares the first link group."""
        client = self.client
        links = {p.getJointInfo(self.robot_id, i, physicsClientId=client)[12].decode(): i
                 for i in range(p.getNumJoints(self.robot_id, physicsClientId=client))}
        links["base_link"] = -1
        self.capsule_links = []
        self.capsule_group_starts = [0]
        indices, primitives = [], []
        for group in CAPSULE_GROUPS:
            for name in group:
                rows = ROBOT_CAPSULES_MM[name]
                indices.extend([len(self.capsule_links)] * len(rows))
                self.capsule_links.append(links[name])
                primitives.extend(rows)
            self.capsule_group_starts.append(len(primitives))
        self.capsule_indices = np.asarray(indices)
        geometry = np.asarray(primitives, dtype=float) / 1000.0
        self.capsule_axes = geometry[:, :6].reshape(-1, 2, 3)
        self.capsule_radii = geometry[:, 6]
        # PyBullet returns the base COM, while the mesh uses the URDF link frame.
        inertial = p.getDynamicsInfo(self.robot_id, -1, physicsClientId=client)[3:5]
        self.base_to_link = p.invertTransform(*inertial)
        torso = p.getCollisionShapeData(self.human_id, -1, physicsClientId=client)
        self.head_offset = next(shape[5] for shape in torso if shape[2] == p.GEOM_SPHERE)

    def _robot_capsules(self):
        base = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)
        frames = [p.multiplyTransforms(*base, *self.base_to_link)]
        states = p.getLinkStates(self.robot_id, self.capsule_links[1:],
                                 computeForwardKinematics=True, physicsClientId=self.client)
        frames.extend(state[4:6] for state in states)
        origins = np.array([frame[0] for frame in frames])
        rotations = np.array([p.getMatrixFromQuaternion(frame[1]) for frame in frames]).reshape(-1, 3, 3)
        # Transform both endpoints of each capsule by its own parent link.
        axes = np.einsum("nij,nkj->nki", rotations[self.capsule_indices], self.capsule_axes)
        axes += origins[self.capsule_indices, None, :]
        return axes[:, 0], axes[:, 1], self.capsule_radii

    def _capsule_features(self, points):
        return capsule_features(self._robot_capsules(), human_capsules(points, self.capsule_config),
                                self.capsule_group_starts)

    def _human_keypoints(self):
        # Ordering is head, left/right shoulder, left/right elbow, left/right hand.
        base, orientation = p.getBasePositionAndOrientation(self.human_id, physicsClientId=self.client)
        if self.capsule_config is not None:
            head = p.multiplyTransforms(base, orientation, self.head_offset, [0, 0, 0, 1])[0]
        else:
            head = np.asarray(base, dtype=np.float32) + [0, 0, 0.38]
        points = [head]
        for key in ("left_shoulder1", "right_shoulder1", "left_elbow", "right_elbow"):
            points.append(np.asarray(p.getLinkState(
                self.human_id, self.human_links[key], computeForwardKinematics=True,
                physicsClientId=self.client)[4], dtype=np.float32))
        for side, offset in (("left", [0.18, -0.18, 0.18]),
                             ("right", [0.18, 0.18, 0.18])):
            wrist_state = p.getLinkState(
                self.human_id, self.human_links[f"{side}_lower_arm"],
                computeForwardKinematics=True, physicsClientId=self.client)
            hand_position = p.multiplyTransforms(
                wrist_state[4], wrist_state[5], offset, [0, 0, 0, 1])[0]
            points.append(np.asarray(hand_position, dtype=np.float32))
        return np.asarray(points, dtype=np.float32)

    def _robot_pose(self):
        state = p.getLinkState(self.robot_id, self.end_link, computeForwardKinematics=True, physicsClientId=self.client)
        return np.asarray(state[4], dtype=np.float32), state[5]

    def _robot_link_positions_world(self):
        """Return base and six articulated-link frame positions in world XYZ."""
        base = p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)[0]
        points = [base]
        for link in self.robot_joint_indices:
            state = p.getLinkState(self.robot_id, link, computeForwardKinematics=True,
                                   physicsClientId=self.client)
            points.append(state[4])
        return np.asarray(points, dtype=np.float32)

    def _robot_capsule_centers_world(self):
        """Return centres of the 37 robot collision-envelope capsules."""
        starts, ends, _ = self._robot_capsules()
        return ((starts + ends) * 0.5).astype(np.float32)

    def _clearance(self):
        points = self._human_keypoints()
        if self.capsule_config is not None:
            gaps, _, _ = self._capsule_features(points)
            return float(gaps.min())
        links = [p.getBasePositionAndOrientation(self.robot_id, physicsClientId=self.client)[0]]
        links.extend(p.getLinkState(self.robot_id, i, computeForwardKinematics=True, physicsClientId=self.client)[4]
                     for i in self.robot_joint_indices)
        if self.simple_baseline:
            links.append(self._robot_pose()[0])
        return float(np.min(np.linalg.norm(points[:, None, :] - np.asarray(links)[None, :, :], axis=2)))

    def _is_collision(self, include_human=True):
        # Scene objects are static collision bodies. Their contacts terminate
        # an episode even though the policy only observes the human features.
        p.performCollisionDetection(physicsClientId=self.client)
        if p.getContactPoints(bodyA=self.robot_id, bodyB=self.robot_id, physicsClientId=self.client):
            return True
        body_ids = self.scene_ids["urdfs"] + self.scene_ids["boxes"]
        if include_human:
            body_ids = [self.human_id] + body_ids
        if self.tool_collision is not None and self.tool_collision.collisions([self.robot_id, *body_ids]):
            return True
        if self.link7_concave_id is not None:
            contacts = p.getClosestPoints(self.robot_id, self.link7_concave_id, 0,
                                          physicsClientId=self.client)
            # The exact mesh is coincident with link7 itself.  Its mounting
            # link is excluded because the physical mating surface is not an
            # obstacle.  All other robot-link contacts are real tool contacts.
            parent = p.getJointInfo(self.robot_id, self.end_link, physicsClientId=self.client)[16]
            if any(hit[3] not in (self.end_link, parent) and hit[8] <= 0 for hit in contacts):
                return True
        return any(p.getContactPoints(bodyA=self.robot_id, bodyB=body_id, physicsClientId=self.client)
                   for body_id in body_ids)

    def _build_true_observation(self, features=None):
        """Build the current noiseless simulator state for the policy buffer."""
        if self.simple_baseline:
            q, dq = self.joints, self.joint_velocities
        else:
            states = p.getJointStates(self.robot_id, self.robot_joint_indices, physicsClientId=self.client)
            q, dq = np.array([state[:2] for state in states]).T
        points = self._human_keypoints()
        ee, orientation = self._robot_pose()
        pose_features = [
            np.clip(q / JOINT_LIMIT_RAD, -1, 1),
            np.clip(dq / JOINT_MAX_SPEED_RAD_S, -1, 1),
            np.clip((self.goal_position - ee) / 2.5, -1, 1),
            np.clip(_orientation_vector(orientation, self.goal_orientation) / math.pi, -1, 1),
            np.clip(points.reshape(-1) / 2.5, -1, 1),
        ]
        if self.capsule_config is not None:
            if features is None:
                features = self._capsule_features(points)
            gaps, directions, _ = features
            return np.concatenate([
                *pose_features,
                np.clip(self.human_keypoint_velocity.reshape(-1) / 2.5, -1, 1),
                np.clip(gaps / self.capsule_config["distance_scale_m"], -1, 1),
                directions.reshape(-1), self.previous_action,
                [1.0 - self.step_count / self.max_episode_steps],
            ]).astype(np.float32)
        values = np.concatenate([
            *pose_features,
            [np.clip(self.last_clearance / self.d_warn, 0, 1)],
            self.previous_action,
            [np.clip(self.reference_progress / max(1, self.reference_step_count()), 0, 1)
             if self.simple_baseline and self.progress_control else
             1.0 - self.step_count / max(1, self.max_episode_steps)],
            *([np.clip(self.human_keypoint_velocity.reshape(-1) / 2.5, -1, 1)]
              if self.simple_baseline and self.human_velocity_observation else []),
            *([[self.previous_gate]] if self.simple_baseline and self.progress_control else []),
        ])
        return values.astype(np.float32)

    def _push_true_observation(self, observation):
        """Store one true state so the policy can receive a delayed sample."""
        self.observation_buffer.append(np.asarray(observation, dtype=np.float32).copy())
        max_size = max(1, int(max(self.observation_delay_choices, default=0)) + 1)
        del self.observation_buffer[:-max_size]

    def _delayed_true_observation(self):
        """Return the state whose timestamp matches the sampled delay."""
        if not self.observation_buffer:
            raise RuntimeError("observation buffer is empty before policy observation")
        index = max(0, len(self.observation_buffer) - 1 - self.observation_delay_steps)
        return self.observation_buffer[index].copy()

    def _policy_observation(self):
        """Apply calibrated episode noise to a delayed state and add history."""
        observation = self._delayed_true_observation()
        q_noise = self.rng.normal(0.0, self.joint_position_noise_std, 6) + self.joint_bias
        dq_noise = self.rng.normal(0.0, self.joint_velocity_noise_std, 6)
        observation[:6] = np.clip(
            observation[:6] + q_noise / JOINT_LIMIT_RAD, -1.0, 1.0)
        observation[6:12] = np.clip(
            observation[6:12] + dq_noise / JOINT_MAX_SPEED_RAD_S, -1.0, 1.0)

        ee_noise = self.rng.normal(0.0, self.ee_position_noise_std, 3)
        observation[12:15] = np.clip(observation[12:15] + ee_noise / 2.5, -1.0, 1.0)
        orientation_noise = self.rng.normal(0.0, self.ee_orientation_noise_std_rad, 3)
        observation[15:18] = np.clip(observation[15:18] + orientation_noise / math.pi, -1.0, 1.0)

        human = observation[18:39].reshape(7, 3)
        human_noise = self.rng.normal(0.0, self.human_keypoint_noise_std, (7, 3))
        human = human + (human_noise + self.human_bias) / 2.5
        if self.human_outlier_probability > 0.0 and self.rng.random() < self.human_outlier_probability:
            keypoint = int(self.rng.integers(0, 7))
            human[keypoint] += self.rng.normal(0.0, self.human_outlier_offset_std / 2.5, 3)
        human = np.clip(human, -1.0, 1.0)
        observation[18:39] = human.reshape(-1)

        observation[39] = np.clip(
            observation[39] + self.rng.normal(0.0, self.clearance_noise_std / self.d_warn),
            0.0, 1.0)
        human_delta = np.clip(
            (human - self.last_observed_human) / self.human_delta_scale, -1.0, 1.0)
        self.last_observed_human = human.copy()
        max_obs_delay = max(1, int(max(self.observation_delay_choices, default=1)))
        max_action_delay = max(1, int(max(self.action_delay_choices, default=1)))
        extra = np.concatenate([
            human_delta.reshape(-1),
            [self.observation_delay_steps / max_obs_delay,
             self.action_delay_steps / max_action_delay],
            self.older_action,
        ])
        return np.concatenate([observation, extra]).astype(np.float32)

    def _observation(self):
        """Return the observation defined by the active environment configuration."""
        if self.simple_baseline:
            return self._build_true_observation()
        return self._policy_observation()

    def _reward(self, action, position_error, orientation_error, collision, timeout=False):
        # Keep reward terms separate so training diagnostics can identify which
        # behavior caused a return change.
        components = {
            "progress": self.progress_weight * (self.previous_position_error - position_error),
            "orientation_progress": (self.orientation_weight * self.orientation_progress_scale
                                     * (self.previous_orientation_error - orientation_error)),
            "action_penalty": -self.action_weight * float(np.dot(action, action)),
            "smooth_penalty": -self.smooth_weight * float(np.dot(
                action[:6] - self.previous_action[:6], action[:6] - self.previous_action[:6])),
            "distance_penalty": (-self.distance_weight * ((self.d_warn - self.last_clearance) / self.d_warn) ** 2
                                 if self.last_clearance < self.d_warn else 0.0),
            "safe_distance_penalty": (-self.fixed_safe_penalty if self.last_clearance <= self.d_safe else 0.0),
            "collision_penalty": -self.collision_penalty if collision else 0.0,
            "time_penalty": -self.time_penalty,
            "timeout_penalty": -self.timeout_penalty if timeout else 0.0,
        }
        success = position_error <= self.position_tolerance and orientation_error <= self.orientation_tolerance and not collision
        components["goal_reward"] = self.goal_reward if success else 0.0
        components["total"] = float(sum(components.values()))
        return components, success

    def _write_rewards(self, components):
        # The training script also writes these values. This hook lets the env
        # be used independently with any SummaryWriter-compatible object.
        if self.summary_writer is not None:
            for name, value in components.items():
                self.summary_writer.add_scalar(f"reward/{name}", float(value), self.global_step)

    def _capsule_info(self, features):
        distances, directions, parts = features
        return {"link_distances_m": distances, "link_directions_world": directions,
                "nearest_human_parts": [HUMAN_PARTS[i] for i in parts],
                "current_d_min_m": float(distances.min())}

    def _reset_baseline(self, options):
        """Initialize directly from configured motion profiles and hole poses."""
        self.step_count = 0
        self.previous_action.fill(0)
        self.previous_gate = 0.0
        self.joints = self.initial_joints.copy()
        self.joint_velocities.fill(0)
        self.reference_progress = 0.0
        self._set_robot_configuration(self.joints)
        profiles = self.config.get("baseline_human_profiles", [])
        profile = options.get("scenario")
        if profile is not None:
            profile_index = int(profile.get("scenario_id", options.get("human_profile", 0)))
        else:
            profile_index = int(options["human_profile"] if "human_profile" in options
                                else self.rng.integers(len(profiles)))
            profile = profiles[profile_index]
        default_hole = profile.get("hole") if profile is not None else None
        self.goal_hole = int(options["hole"] if "hole" in options
                             else default_hole if default_hole is not None
                             else self.rng.choice(list(self.goal_poses)))
        self.goal_position, self.goal_orientation = self.goal_poses[self.goal_hole]
        self.human_base_position = np.asarray(profile["base_m"], dtype=float)
        self.human_base_yaw = math.radians(profile["yaw_deg"])
        self.human_motion_axis = np.asarray(profile.get("motion_axis", [1, 0, 0]), dtype=float).copy()
        if np.linalg.norm(self.human_motion_axis) > 0:
            self.human_motion_axis /= np.linalg.norm(self.human_motion_axis)
        self.human_motion_amplitude = float(profile.get("motion_amplitude_m",
                                                        self.config.get("human_base_sway_m", 0.08)))
        self.human_motion_period = float(profile.get("motion_period_s",
                                                     self.config.get("human_animation_period_s", 3.5)))
        self.human_motion_kind = str(profile.get("motion_kind", "sinusoidal"))
        self.human_joint_motion_scale = float(profile.get("joint_motion_scale", 1.0))
        self.human_phase = float(profile["phase_s"] + options.get("phase_offset_s", 0.0))
        self._set_human_pose(self.human_phase, self.human_base_position)
        ee, orientation = self._robot_pose()
        self.previous_position_error = float(np.linalg.norm(self.goal_position - ee))
        self.previous_orientation_error = _quat_error(orientation, self.goal_orientation)
        info = {"goal_hole": self.goal_hole, "human_profile": profile_index}
        self.previous_human_keypoints = self._human_keypoints().copy()
        if self.capsule_config is not None:
            # No previous sensor frame at reset. Never read a future human pose.
            self.human_keypoint_velocity.fill(0)
            features = self._capsule_features(self.previous_human_keypoints)
            self.last_clearance = float(features[0].min())
            info.update(self._capsule_info(features), d_min_m=self.last_clearance)
            return self._build_true_observation(features), info
        self.last_clearance = self._clearance()
        self.human_keypoint_velocity = self._estimate_human_velocity(
            self.human_phase, self.human_base_position)
        return self._observation(), info

    def _estimate_human_velocity(self, phase, base_position):
        epsilon = 0.005
        self._set_human_pose(phase - epsilon, base_position)
        previous = self._human_keypoints()
        self._set_human_pose(phase + epsilon, base_position)
        following = self._human_keypoints()
        self._set_human_pose(phase, base_position)
        return ((following - previous) / (2 * epsilon)).astype(np.float32)

    def reference_step_count(self, hole=None):
        hole = self.goal_hole if hole is None else int(hole)
        motion = self.reference_goals[hole] - self.initial_joints
        return math.ceil(np.max(np.abs(motion) / self.action_scale) / 0.62)

    def preview_reference_progress(self, gate=1.0, lookahead=1):
        """Check one command, or a short repeated reference rollout."""
        if not self.progress_control:
            raise RuntimeError("Reference progress control is disabled")
        start = self.joints.copy()
        count = self.reference_step_count()
        samples = int(self.config.get("baseline_motion_samples", 6))
        collision = False
        current = start
        goal = self.reference_goals[self.goal_hole]
        for future_step in range(max(1, int(lookahead))):
            next_progress = float(np.clip(self.reference_progress + gate * (future_step + 1), 0, count))
            nominal = self.initial_joints + (next_progress / count) * (goal - self.initial_joints)
            target = np.clip(nominal, self.lower_limits, self.upper_limits)
            for index in range(1, samples + 1):
                fraction = index / samples
                self._set_robot_configuration(current + fraction * (target - current))
                time = self.human_phase + (self.step_count + future_step + fraction) / self.control_hz
                self._set_human_pose(time, self.human_base_position)
                if self._is_collision():
                    collision = True
                    break
            if collision:
                break
            current = target
        self._set_robot_configuration(start)
        self._set_human_pose(self.human_phase + self.step_count / self.control_hz,
                             self.human_base_position)
        return not collision

    def _step_baseline(self, action):
        """Advance a bounded kinematic command, sampling contacts along the move."""
        action = np.asarray(action, dtype=np.float32).reshape(self.action_dimension)
        if not np.isfinite(action).all():
            raise ValueError("Non-finite action")
        action = np.clip(action, -1, 1)
        start = self.joints.copy()
        if self.residual_scale:
            count = self.reference_step_count()
            if self.progress_control:
                gate = float(np.clip(action[6], -1, 1))
                self.reference_progress = float(np.clip(self.reference_progress + gate, 0, count))
            else:
                gate = 1.0
                self.reference_progress = min(float(count), self.step_count + 1)
            motion = self.reference_goals[self.goal_hole] - self.initial_joints
            phase = min(1.0, self.reference_progress / count)
            nominal = self.initial_joints + phase * motion
            # Reduce corrections near the tight final approach. Recompute the
            # command from the absolute reference so residuals do not accrue.
            taper = min(1.0, max(0.0, (1.0 - phase) / 0.25))
            delta = nominal + (self.residual_scale * taper) * action[:6] - start
            delta = np.clip(delta, -self.action_scale, self.action_scale)
        else:
            delta = action * self.action_scale
        target = np.clip(start + delta, self.lower_limits, self.upper_limits)
        samples = int(self.config.get("baseline_motion_samples", 6))
        if self.config.get("adaptive_samples"):
            # 大幅度或多轴联动时加密，关节无位移也检查人体运动。
            samples = max(6, samples, math.ceil(np.linalg.norm(target - start) / 0.005))
        self.last_sample_budget = samples
        collision = False
        # Include the starting pose in the swept minimum. The observation
        # instead describes the current pose and its corresponding directions.
        features = None
        clearance = self._clearance() if self.capsule_config is not None else float("inf")
        for index in range(1, samples + 1):
            fraction = index / samples
            self.joints = start + fraction * (target - start)
            self._set_robot_configuration(self.joints)
            time = self.human_phase + (self.step_count + fraction) / self.control_hz
            self._set_human_pose(time, self.human_base_position)
            if self.capsule_config is not None:
                features = self._capsule_features(self._human_keypoints())
                clearance = min(clearance, float(features[0].min()))
            else:
                clearance = min(clearance, self._clearance())
            collision = self._is_collision()
            if collision:
                break
        self.joint_velocities = (self.joints - start) * (self.control_hz / fraction)
        self.step_count += 1
        self.global_step += 1
        ee, orientation = self._robot_pose()
        keypoints = self._human_keypoints()
        self.human_keypoint_velocity = (
            (keypoints - self.previous_human_keypoints) * (self.control_hz / fraction)
            if self.previous_human_keypoints is not None
            else np.zeros((7, 3), dtype=np.float32))
        self.previous_human_keypoints = keypoints.copy()
        position_error = float(np.linalg.norm(self.goal_position - ee))
        orientation_error = _quat_error(orientation, self.goal_orientation)
        self.last_clearance = clearance
        timed_out = (self.step_count >= self.max_episode_steps and not collision
                     and (position_error > self.position_tolerance
                          or orientation_error > self.orientation_tolerance))
        components, success = self._reward(action[:6], position_error, orientation_error,
                                           collision, timeout=timed_out)
        self._write_rewards(components)
        self.previous_position_error = position_error
        self.previous_orientation_error = orientation_error
        self.previous_action = action[:6].copy()
        self.previous_gate = float(action[6]) if self.progress_control else 0.0
        info = {"reward_components": components, "d_min_m": clearance, "collision": collision,
                "success": success, "position_error_m": position_error,
                "orientation_error_deg": math.degrees(orientation_error),
                "reference_progress": self.reference_progress}
        if features is not None:
            info.update(self._capsule_info(features))
        obs = self._build_true_observation(features)
        info.update({"joint_positions_rad": self.joints.copy(),
                     "end_effector_position_m": ee.copy(),
                     "human_keypoints_m": keypoints.copy()})
        if self.config.get("record_link_positions", False):
            info["robot_link_positions_world_m"] = self._robot_link_positions_world()
            info["robot_capsule_centres_world_m"] = self._robot_capsule_centers_world()
        truncated = bool(timed_out and not success)
        info["timeout"] = truncated
        info["sweep_samples"] = index
        info["step_fraction"] = float(fraction)
        return obs, components["total"], bool(collision or success), truncated, info

    def reset(self, *, seed=None, options=None):
        # Sample a new human placement and a reachable joint-space goal. The
        # policy only observes the resulting end-effector pose error.
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if self.simple_baseline:
            return self._reset_baseline(options or {})
        self.step_count = 0
        self.previous_action.fill(0)
        self.older_action.fill(0)
        self.applied_action.fill(0)
        initial = np.asarray([0.066, -0.331, -2.344, 1.785, 0.264, -0.066], dtype=np.float32)
        self.command_position = initial.copy()
        # Sample slow-changing sensor and controller parameters once per
        # episode. White noise is sampled independently at each observation.
        self.observation_delay_steps = int(self.rng.choice(self.observation_delay_choices))
        self.action_delay_steps = int(self.rng.choice(self.action_delay_choices))
        self.joint_position_noise_std = float(self.config.get("joint_position_noise_std_rad", 0.001))
        self.joint_velocity_noise_std = float(self.config.get("joint_velocity_noise_std_rad_s", 0.01))
        self.ee_position_noise_std = float(self.config.get("ee_position_noise_std_m", 0.002))
        self.ee_orientation_noise_std_rad = math.radians(
            float(self.config.get("ee_orientation_noise_std_deg", 0.2)))
        self.human_keypoint_noise_std = float(self.config.get("human_keypoint_noise_std_m", 0.01))
        self.human_outlier_probability = float(self.config.get("human_outlier_probability", 0.01))
        self.human_outlier_offset_std = float(self.config.get("human_outlier_offset_std_m", 0.05))
        self.clearance_noise_std = float(self.config.get("clearance_noise_std_m", 0.005))
        human_bias_range = float(self.config.get("human_bias_range_m", 0.02))
        self.joint_bias = self.rng.uniform(
            -float(self.config.get("joint_bias_range_rad", 0.006)),
            float(self.config.get("joint_bias_range_rad", 0.006)), 6).astype(np.float32)
        self.human_bias = self.rng.uniform(
            -human_bias_range, human_bias_range, (7, 3)).astype(np.float32)
        controller_range = self.config.get("controller_alpha_range", [0.75, 0.95])
        self.controller_alpha = float(self.rng.uniform(controller_range[0], controller_range[1]))
        self.action_buffer = [np.zeros(6, dtype=np.float32) for _ in range(self.action_delay_steps)]
        self.observation_buffer = []
        self.last_observed_human.fill(0)
        accepted = False
        max_attempts = int(self.config.get("reset_max_attempts", 40))
        for _ in range(max_attempts):
            self._set_robot_configuration(initial)
            for human_joint in self.human_joint_indices.values():
                p.resetJointState(self.human_id, human_joint, 0.0,
                                  targetVelocity=0.0, physicsClientId=self.client)
            p.resetBasePositionAndOrientation(self.human_id, [20.0, 20.0, 20.0],
                                               [0, 0, 0, 1], physicsClientId=self.client)
            self.goal_hole, goal_position, goal_orientation = self._select_random_hole_goal()
            self._set_robot_configuration(initial)
            goal_joints = self._goal_ik(goal_position, goal_orientation, initial)
            self._set_robot_configuration(initial)
            if goal_joints is None or not self._static_path_clear(initial, goal_joints):
                continue
            human_base = self._sample_human_base_for_goal(goal_position)
            yaw_low, yaw_high = np.deg2rad(self.config.get(
                "human_motion_yaw_range_deg", [-180.0, 0.0]))
            human_yaw = float(self.rng.uniform(yaw_low, yaw_high))
            self.human_base_yaw = human_yaw
            human_phase = float(self.rng.uniform(
                0.0, self.config.get("human_animation_period_s", 3.5)))
            self._set_human_pose(human_phase, human_base)
            if not self._dynamic_path_clear(initial, goal_joints, human_base, human_phase):
                continue
            self.goal_position = np.asarray(goal_position, dtype=np.float32)
            self.goal_orientation = goal_orientation
            self.goal_joints = goal_joints
            self.human_base_position = human_base
            self.human_base_yaw = human_yaw
            self.human_phase = human_phase
            accepted = True
            break
        self._set_robot_configuration(initial)
        if not accepted:
            raise RuntimeError(
                f"No collision-free path to hole{self.goal_hole} after {max_attempts} human/goal samples")
        ee, orientation = self._robot_pose()
        self.previous_position_error = float(np.linalg.norm(self.goal_position - ee))
        self.previous_orientation_error = _quat_error(orientation, self.goal_orientation)
        self.last_clearance = self._clearance()
        self._set_human_pose(self.human_phase, self.human_base_position)
        true_observation = self._build_true_observation()
        self.observation_buffer = [true_observation.copy()
                                   for _ in range(self.observation_delay_steps + 1)]
        self.last_observed_human = true_observation[18:39].reshape(7, 3).copy()
        return self._observation(), {
            "goal_position": self.goal_position.copy(),
            "goal_orientation": list(self.goal_orientation),
            "goal_hole": self.goal_hole,
            "human_base_position": self.human_base_position.copy(),
            "human_base_yaw_rad": self.human_base_yaw,
            "human_motion_phase": self.human_phase,
            "goal_joint_solution_for_path_check_only": self.goal_joints.copy(),
            "observation_delay_steps": self.observation_delay_steps,
            "action_delay_steps": self.action_delay_steps,
            "controller_alpha": self.controller_alpha,
        }

    def step(self, action):
        # Convert normalized DSAC action to radians, hold it for the simulator
        # substeps, then calculate the terminal flags and reward components.
        if self.simple_baseline:
            return self._step_baseline(action)
        requested_action = np.asarray(action, dtype=np.float32).reshape(6)
        requested_action = np.clip(requested_action, -1, 1)
        self.action_buffer.append(requested_action.copy())
        applied_action = self.action_buffer.pop(0)
        self.applied_action = applied_action.copy()
        delta = applied_action * self.action_scale
        q = np.asarray([p.getJointState(self.robot_id, i, physicsClientId=self.client)[0] for i in self.robot_joint_indices])
        raw_target = np.clip(q + delta, -JOINT_LIMIT_RAD, JOINT_LIMIT_RAD)
        self.command_position += self.controller_alpha * (raw_target - self.command_position)
        target = np.clip(self.command_position, -JOINT_LIMIT_RAD, JOINT_LIMIT_RAD)
        for substep in range(self.control_steps):
            sim_time = ((self.step_count * self.control_steps + substep) / self.sim_hz)
            self._set_human_pose(self.human_phase + sim_time, self.human_base_position)
            p.setJointMotorControlArray(self.robot_id, self.robot_joint_indices, p.POSITION_CONTROL,
                                        targetPositions=target.tolist(), forces=[10000] * 6, physicsClientId=self.client)
            p.stepSimulation(physicsClientId=self.client)
        self.step_count += 1
        self.global_step += 1
        ee, orientation = self._robot_pose()
        position_error = float(np.linalg.norm(self.goal_position - ee))
        orientation_error = _quat_error(orientation, self.goal_orientation)
        self.last_clearance = self._clearance()
        collision = self._is_collision()
        timeout = (self.step_count >= self.max_episode_steps and not collision
                   and (position_error > self.position_tolerance
                        or orientation_error > self.orientation_tolerance))
        components, success = self._reward(applied_action, position_error, orientation_error,
                                           collision, timeout=timeout)
        self._write_rewards(components)
        self.previous_position_error = position_error
        self.previous_orientation_error = orientation_error
        self.older_action = self.previous_action.copy()
        self.previous_action = applied_action.copy()
        self._push_true_observation(self._build_true_observation())
        terminated = bool(collision or success)
        truncated = self.step_count >= self.max_episode_steps and not terminated
        info = {"reward_components": components, "d_min_m": self.last_clearance,
                "position_error_m": position_error,
                "orientation_error_deg": math.degrees(orientation_error),
                "collision": collision, "success": success,
                "timeout": truncated,
                "requested_action": requested_action.copy(),
                "applied_action": applied_action.copy(),
                "joint_positions_rad": np.asarray([p.getJointState(
                    self.robot_id, i, physicsClientId=self.client)[0]
                    for i in self.robot_joint_indices], dtype=np.float32),
                "end_effector_position_m": ee.copy(),
                "human_keypoints_m": self._human_keypoints().copy(),
                "observation_delay_steps": self.observation_delay_steps,
                "action_delay_steps": self.action_delay_steps}
        if self.config.get("record_link_positions", False):
            info["robot_link_positions_world_m"] = self._robot_link_positions_world()
            info["robot_capsule_centres_world_m"] = self._robot_capsule_centers_world()
        return self._observation(), components["total"], terminated, truncated, info

    def close(self):
        if p.isConnected(self.client):
            p.disconnect(self.client)
        shutil.rmtree(self.scene_temp_dir, ignore_errors=True)


def make_cr35_env(config=None, render=False, summary_writer=None, seed=None):
    return CR35DynamicAvoidanceEnv(config=config, render=render, summary_writer=summary_writer, seed=seed)


def action_to_joint_delta(action, action_scale_rad):
    return np.clip(np.asarray(action, dtype=np.float32).reshape(6), -1, 1) * np.asarray(action_scale_rad, dtype=np.float32)


def write_tensorboard_reward(writer, reward_components, step):
    if writer is not None:
        for name, value in reward_components.items():
            writer.add_scalar(f"reward/{name}", float(value), step)
