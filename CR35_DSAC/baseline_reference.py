"""Verify joint-space demonstrations and evaluate the first DSAC policy."""

import math

import numpy as np


def baseline_cases(env, phase_offsets=(0.0,)):
    cases = []
    for index, profile in enumerate(env.config.get("baseline_human_profiles", [])):
        holes = [int(profile["hole"])] if "hole" in profile else list(env.goal_poses)
        for hole in holes:
            for offset in phase_offsets:
                cases.append({"hole": hole, "scenario_id": int(profile.get("scenario_id", index)),
                              "scenario": profile, "phase_offset_s": float(offset)})
    return cases


def collect_reference(env):
    """Replay each reference with the same action limits and checks as the actor."""
    goals = dict(env.reference_goals)
    for hole, pose in env.goal_poses.items():
        if hole in goals:
            continue
        env._set_robot_configuration(env.initial_joints)
        joints = env._goal_ik(*pose, env.initial_joints)
        if joints is None:
            raise RuntimeError(f"No reference IK for hole{hole}")
        goals[hole] = joints
    env.reference_goals = goals
    observations, actions, results = [], [], []
    for case in baseline_cases(env):
        obs, _ = env.reset(options=case)
        demo_start = len(observations)
        start, goal = env.joints.copy(), goals[case["hole"]]
        count = math.ceil(np.max(np.abs(goal - start) / env.action_scale) / 0.62)
        minimum = env.last_clearance
        for index in range(1, count + 1):
            action = (np.array([0.] * 6 + ([1.] if env.progress_control else []))
                      if env.progress_control else np.zeros(6) if env.residual_scale
                      else (start + (goal - start) * index / count - env.joints) / env.action_scale)
            observations.append(obs)
            actions.append(action)
            obs, _, terminated, truncated, info = env.step(action)
            minimum = min(minimum, info["d_min_m"])
            if terminated or truncated:
                break
        result = episode_result(case, info, minimum, index)
        results.append(result)
        if env.capsule_config is not None:
            result["minimum_capsule_gap_m"] = result.pop("minimum_keypoint_distance_m")
            result["accepted"] = bool(info["success"] and minimum > env.d_safe)
            # Filter the entire demonstration, including its prefix. Reset can
            # still draw the blocked scenario for online exploration.
            if not result["accepted"]:
                del observations[demo_start:]
                del actions[demo_start:]
        elif not info["success"] or minimum <= env.d_safe:
            raise RuntimeError(f"Reference did not pass: {results[-1]}")
    if not observations:
        raise RuntimeError("No eligible reference demonstrations. Review reference_validation distances.")
    return (np.asarray(observations, dtype=np.float32),
            np.asarray(actions, dtype=np.float32), results, goals)


def collect_wait_demonstrations(env, cases, lookahead=4):
    """Collect frozen examples from a collision-checked wait-and-advance expert."""
    observations, actions, results = [], [], []
    for case_index, case in enumerate(cases):
        obs, _ = env.reset(options=case)
        minimum = env.last_clearance
        for step in range(env.max_episode_steps):
            if env.preview_reference_progress(1.0, lookahead=lookahead):
                gate = 1.0
            elif env.preview_reference_progress(0.0):
                gate = 0.0
            elif env.preview_reference_progress(-1.0):
                gate = -1.0
            else:
                # The scene is rejected during dataset construction. Keep an
                # explicit failed row here so a stale manifest cannot pass.
                gate = 0.0
            action = np.asarray([0.0] * 6 + [gate], dtype=np.float32)
            observations.append(obs.copy())
            actions.append(action)
            obs, _, terminated, truncated, info = env.step(action)
            minimum = min(minimum, info["d_min_m"])
            if terminated or truncated:
                break
        result = episode_result(case, info, minimum, step + 1)
        result["expert_gate_sequence"] = [float(value[-1]) for value in actions[-result["steps"]:][-40:]]
        results.append(result)
        if not result["success"] or result["collision"]:
            print(f"Expert failed scenario {case_index}: {result}", flush=True)
    return (np.asarray(observations, dtype=np.float32),
            np.asarray(actions, dtype=np.float32), results)


def episode_result(case, info, minimum, steps):
    return {
        **case, "steps": steps, "success": info["success"], "collision": info["collision"],
        "timeout": bool(steps >= 160 and not info["success"] and not info["collision"]),
        "minimum_keypoint_distance_m": minimum, "position_error_m": info["position_error_m"],
        "orientation_error_deg": info["orientation_error_deg"],
    }


def evaluate_baseline(env, algorithm, torch, cases):
    results = []
    for case in cases:
        obs, _ = env.reset(options=case)
        if env._is_collision():
            raise RuntimeError(f"Rule-wait demonstration starts in collision: {case}")
        minimum = env.last_clearance
        with torch.no_grad():
            for index in range(1, env.max_episode_steps + 1):
                logits = algorithm.networks.policy(torch.from_numpy(obs).unsqueeze(0))
                action = algorithm.networks.create_action_distributions(logits).mode()[0].numpy()
                obs, _, terminated, truncated, info = env.step(action)
                minimum = min(minimum, info["d_min_m"])
                if terminated or truncated:
                    break
        result = episode_result(case, info, minimum, index)
        if env.capsule_config is not None:
            result["minimum_capsule_gap_m"] = result.pop("minimum_keypoint_distance_m")
        results.append(result)
    return results


def fit_reference_actor(env, algorithm, torch, observations, actions, goals, seed):
    """Teach tracking corrections as well as the nominal reference actions."""
    rng = np.random.default_rng(seed)
    # Sample nearby configurations at varying progress along each reference.
    # Recompute the real 47 features and label a correction toward the line.
    augmented_obs, augmented_act = list(observations), list(actions)
    # Unverified perturbations can reintroduce rejected demonstration labels.
    augmentation_cases = baseline_cases(env) if env.capsule_config is None else []
    for case in augmentation_cases:
        env.reset(options=case)
        start, goal = env.joints.copy(), goals[case["hole"]]
        motion = goal - start
        count = math.ceil(np.max(np.abs(motion) / env.action_scale) / 0.62)
        for _ in range(360):
            progress = rng.uniform(0, 1)
            line = start + progress * motion
            env.joints = np.clip(line + rng.normal(0, 0.018, 6),
                                 env.lower_limits, env.upper_limits)
            env._set_robot_configuration(env.joints)
            env.step_count = min(int(progress * count), env.max_episode_steps - 1)
            env.joint_velocities = motion * env.control_hz / count
            env.previous_action = (motion / count / env.action_scale).astype(np.float32)
            env._set_human_pose(env.human_phase + env.step_count / env.control_hz,
                                env.human_base_position)
            env.last_clearance = env._clearance()
            next_line = start + min(progress + 1 / count, 1) * motion
            delta = next_line - line + 0.35 * (line - env.joints)
            augmented_obs.append(env._observation())
            augmented_act.append(np.clip(delta / env.action_scale, -1, 1))

    states = torch.as_tensor(np.asarray(augmented_obs), dtype=torch.float32)
    targets = torch.as_tensor(np.asarray(augmented_act), dtype=torch.float32)
    policy = algorithm.networks.policy
    # DSAC's exploration starts near the demonstrated actions.
    with torch.no_grad():
        policy.log_std.fill_(-2.8)
        algorithm.networks.log_alpha.fill_(math.log(0.02))
    optimizer = algorithm.networks.policy_optimizer
    optimizer.param_groups[0]["lr"] = 0.001
    for _ in range(2800):
        indices = torch.randint(len(states), (128,))
        logits = policy(states[indices])
        action = algorithm.networks.create_action_distributions(logits).mode()
        loss = (action - targets[indices]).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
    optimizer.param_groups[0]["lr"] = 3e-5
    return states, targets
