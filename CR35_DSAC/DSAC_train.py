r"""Train DSAC-V2 on the CR35-35/2.2C environment.

This entry point reuses the DSAC-V2 implementation from D:\code\DSAC-v2 but
keeps the CR35 environment, replay buffer, logging, and checkpoint contract
local. The policy contract records the action layout for each experiment.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
DSAC_ROOT = Path(r"D:\code\DSAC-v2")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DSAC_ROOT))

from cr35_env import make_cr35_env


def _load_torch():
    try:
        import torch
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch is required. Run this script with the DSAC-v2/DSAC2.0 environment."
        ) from exc
    return torch


class JsonlSummaryWriter:
    """Fallback writer when TensorBoard is not installed."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.stream = self.path.open("a", encoding="utf-8")

    def add_scalar(self, tag, value, step):
        self.stream.write(json.dumps({"tag": tag, "value": float(value), "step": int(step)}) + "\n")

    def flush(self):
        self.stream.flush()

    def close(self):
        self.stream.close()


def make_writer(log_dir):
    try:
        from torch.utils.tensorboard import SummaryWriter
        return SummaryWriter(log_dir=str(log_dir), flush_secs=20)
    except Exception:
        return JsonlSummaryWriter(Path(log_dir) / "scalars.jsonl")


class Replay:
    """Small uniform replay buffer with the tensors expected by DSAC_V2."""
    def __init__(self, capacity, obs_dim, action_dim, seed):
        self.rng = np.random.default_rng(seed)
        self.obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.next_obs = np.zeros((capacity, obs_dim), dtype=np.float32)
        self.act = np.zeros((capacity, action_dim), dtype=np.float32)
        self.rew = np.zeros(capacity, dtype=np.float32)
        self.done = np.zeros(capacity, dtype=np.float32)
        self.capacity = capacity
        self.index = 0
        self.size = 0

    def add(self, obs, action, reward, next_obs, done):
        i = self.index
        self.obs[i] = obs
        self.act[i] = action
        self.rew[i] = reward
        self.next_obs[i] = next_obs
        self.done[i] = float(done)
        self.index = (i + 1) % self.capacity
        self.size = min(self.size + 1, self.capacity)

    def sample(self, batch_size, torch):
        indices = self.rng.integers(0, self.size, size=batch_size)
        return {
            "obs": torch.as_tensor(self.obs[indices]),
            "act": torch.as_tensor(self.act[indices]),
            "rew": torch.as_tensor(self.rew[indices]),
            "obs2": torch.as_tensor(self.next_obs[indices]),
            "done": torch.as_tensor(self.done[indices]),
        }


def build_contract(env, policy_id):
    # Persist this contract beside every checkpoint. The C++ adapter uses it to
    # reject policies trained for another robot, action mode, or dimension.
    contract = {
        "policy_id": policy_id,
        "robot_model": "CR35-35/2.2C",
        "dof": 6,
        "action_mode": ("reference_progress_joint_residual" if env.progress_control
                        else "reference_joint_position_residual" if env.residual_scale else "joint_delta"),
        "action_unit": "normalized",
        "action_dimension": int(env.action_space.shape[0]),
        "observation_dimension": int(env.observation_space.shape[0]),
        "action_low": env.action_space.low.tolist(),
        "action_high": env.action_space.high.tolist(),
        "action_scale_rad": env.action_scale.tolist(),
        "control_hz": env.control_hz,
        "sim_hz": env.sim_hz,
        "d_warn_m": env.d_warn,
        "d_safe_m": env.d_safe,
        "goal_position_tolerance_m": env.position_tolerance,
        "goal_orientation_tolerance_deg": np.degrees(env.orientation_tolerance),
        "human_representation": "seven_keypoints",
        "human_motion_features": (["keypoint_position", "keypoint_velocity"]
                                  if env.human_velocity_observation else ["keypoint_position"]),
        "human_velocity_estimator": ("central_difference_at_reset_forward_difference_10hz"
                                     if env.human_velocity_observation else None),
        "observation_layout": ("q6_dq6_pose_error6_keypoints21_point_clearance1_action6_progress1_velocity21_gate1"
                               if env.human_velocity_observation and env.progress_control
                               else "standard_47"),
        "deployment_human_representation": "seven_keypoints",
        "reference_residual_scale_rad": env.residual_scale,
        "reference_progress_control": env.progress_control,
        "execution_domain": "kinematic_simulation" if env.simple_baseline else "dynamic_simulation",
    }
    if env.capsule_config is not None:
        from cr35_env import CAPSULE_GROUPS, HUMAN_PARTS, ROBOT_CAPSULES_MM
        contract.update(
            observation_layout="q6_dq6_pose_error6_keypoints21_velocity21_gap7_direction21_action6_remaining1",
            human_velocity_estimator="zero_at_reset_then_backward_difference",
            keypoint_order=["head", "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                            "left_hand", "right_hand"],
            capsule_distance={
                "human": env.capsule_config, "human_parts": list(HUMAN_PARTS),
                "robot_groups": [list(group) for group in CAPSULE_GROUPS],
                "robot_local_axes_radius_mm": {name: [list(row) for row in rows]
                                              for name, rows in ROBOT_CAPSULES_MM.items()},
                "direction": "robot_axis_to_human_axis_world_xyz_zero_when_coincident",
                "gap": "signed_axis_distance_minus_radii_divided_by_distance_scale_m_clipped_to_unit_range",
                "reward_distance": "minimum_sampled_gap_over_action_including_start",
                "velocity_scale_m_s": 2.5, "position_scale_m": 2.5,
            })
    return contract


def build_algorithm(torch, obs_dim, save_contract, baseline=False):
    # Network widths match the existing DSAC-v2 MLP implementation. The action
    # bounds remain normalized because CR35 radians are applied by the env and
    # later by the deployment adapter.
    sys.path.insert(0, str(DSAC_ROOT))
    from dsac_v2 import DSAC_V2

    kwargs = {
        "algorithm": "DSAC_V2",
        "action_type": "continu",
        "obsv_dim": obs_dim,
        "action_dim": int(save_contract["action_dimension"]),
        "action_high_limit": np.asarray(save_contract["action_high"], dtype=np.float32),
        "action_low_limit": np.asarray(save_contract["action_low"], dtype=np.float32),
        "value_func_name": "ActionValueDistri",
        "value_func_type": "MLP",
        "value_hidden_sizes": [256, 256, 256],
        "value_hidden_activation": "gelu",
        "value_output_activation": "linear",
        "value_min_log_std": -8,
        "value_max_log_std": 8,
        "policy_func_name": "StochaPolicy",
        "policy_func_type": "MLP",
        "policy_act_distribution": "TanhGaussDistribution",
        "policy_hidden_sizes": [256, 256, 256],
        "policy_hidden_activation": "gelu",
        "policy_output_activation": "linear",
        "policy_min_log_std": -20,
        "policy_max_log_std": 0.5,
        "policy_std_type": "parameter",
        "policy_zero_mean_output": False,
        "value_learning_rate": 3e-4,
        "policy_learning_rate": 3e-4,
        "alpha_learning_rate": 3e-4,
        "gamma": 0.99,
        "tau": 0.005,
        "auto_alpha": True,
        "alpha": 0.2,
        "target_entropy": -float(save_contract["action_dimension"]),
        "min_log_alpha": -5.0,
        "max_log_alpha": 2.0,
        "grad_clip_norm": 10.0,
        "delay_update": 2,
        "TD_bound": 1,
        "bound": True,
        "cnn_shared": False,
        "value_func_type": "MLP",
    }
    if baseline:
        kwargs.update(auto_alpha=False, alpha=0.02, bc_regularization_weight=1.0,
                      policy_learning_rate=3e-5, policy_zero_mean_output=True)
    kwargs["save_contract"] = save_contract
    return DSAC_V2(**kwargs)


def parse_args():
    parser = argparse.ArgumentParser(description="Train DSAC-V2 for CR35-35/2.2C")
    parser.add_argument("--config", default=str(ROOT / "config.yaml"))
    parser.add_argument("--output", default=str(ROOT / "runs" / "dsac_v2_cr35"))
    parser.add_argument("--max-steps", type=int, default=200000)
    parser.add_argument("--warmup-steps", type=int, default=5000)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--replay-capacity", type=int, default=300000)
    parser.add_argument("--seed", type=int, default=35)
    parser.add_argument("--save-interval", type=int, default=10000)
    parser.add_argument("--log-interval", type=int, default=100)
    parser.add_argument("--render", action="store_true")
    parser.add_argument("--resume", default=None)
    return parser.parse_args()


def load_config(path):
    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read CR35_DSAC/config.yaml") from exc
    with Path(path).open("r", encoding="utf-8") as stream:
        return yaml.safe_load(stream) or {}


def load_timing_config(path):
    """Keep the historical reference-timing scene generators on their original geometry features."""
    config = load_config(path)
    if config.pop("capsule_distance", None) is not None:
        config.update(action_mode="reference_progress_joint_residual", action_dimension=7,
                      baseline_progress_control=True, baseline_residual_scale_rad=0.006,
                      observation_dimension=69)
    return config


def main():
    args = parse_args()
    torch = _load_torch()
    torch.set_num_threads(2)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    output = Path(args.output)
    env_config = load_config(args.config)
    env = make_cr35_env(config=env_config, render=args.render, seed=args.seed)
    contract = build_contract(env, policy_id=f"dsac_v2_cr35_seed{args.seed}")

    algorithm = build_algorithm(torch, env.observation_space.shape[0], contract, env.simple_baseline)
    if args.resume:
        saved_contract_path = Path(args.resume).with_name("policy_contract.json")
        saved_contract = json.loads(saved_contract_path.read_text(encoding="utf-8"))
        saved_mode = saved_contract.get("policy_action_semantics", saved_contract["action_mode"])
        if (saved_contract.get("action_mode") != contract["action_mode"]
                or saved_mode != contract["action_mode"]
                or saved_contract["observation_dimension"] != contract["observation_dimension"]
                or saved_contract["action_dimension"] != contract["action_dimension"]
                or saved_contract.get("capsule_distance") != contract.get("capsule_distance")
                or saved_contract.get("reference_residual_scale_rad", 0.0) != env.residual_scale):
            env.close()
            raise ValueError("Checkpoint observation or action contract differs from the active configuration")
        algorithm.networks.load_state_dict(torch.load(args.resume, map_location="cpu", weights_only=True))

    output.mkdir(parents=True, exist_ok=True)
    writer = make_writer(output / "tensorboard")
    (output / "policy_contract.json").write_text(
        json.dumps(contract, ensure_ascii=False, indent=2), encoding="utf-8")
    (output / "environment_config.yaml").write_text(
        Path(args.config).read_text(encoding="utf-8"), encoding="utf-8")
    replay = Replay(args.replay_capacity, env.observation_space.shape[0],
                    env.action_space.shape[0], args.seed)
    episode_return = 0.0
    episode_index = 0

    try:
        demonstration = None
        if env.simple_baseline:
            from baseline_reference import (baseline_cases, collect_reference, collect_wait_demonstrations, evaluate_baseline,
                                            fit_reference_actor)
            if env.progress_control:
                states, targets, reference = collect_wait_demonstrations(env, baseline_cases(env))
                goals = env.reference_goals
                if not all(row["success"] for row in reference):
                    raise RuntimeError("One or more fixed training scenarios have no verified waiting plan")
            else:
                states, targets, reference, goals = collect_reference(env)
            (output / "reference_validation.json").write_text(json.dumps(reference, indent=2), encoding="utf-8")
            passed = sum(row.get("accepted", row["success"]) for row in reference)
            print("Reference trajectories passed:", passed, "/", len(reference), flush=True)
            if env.progress_control:
                demonstration = torch.from_numpy(states), torch.from_numpy(targets)
                if not args.resume:
                    with torch.no_grad():
                        algorithm.networks.policy.log_std.fill_(-1.8)
            elif env.residual_scale:
                demonstration = torch.from_numpy(states), torch.from_numpy(targets)
                if not args.resume:
                    with torch.no_grad():
                        algorithm.networks.policy.log_std.fill_(-1.7)
            elif not args.resume:
                demonstration = fit_reference_actor(env, algorithm, torch, states, targets, goals, args.seed)
                torch.save(algorithm.networks.state_dict(), output / "checkpoint_imitation.pt")
                results = evaluate_baseline(env, algorithm, torch, baseline_cases(env))
                (output / "imitation_evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
                print("Imitation evaluation:", sum(row["success"] for row in results), "/", len(results), flush=True)
            else:
                demonstration = torch.from_numpy(states), torch.from_numpy(targets)
        obs, _ = env.reset(seed=args.seed)
        # The loop owns environment interaction and replay insertion. Every
        # environment reward component is logged before each learner update.
        for step in range(1, args.max_steps + 1):
            if demonstration is None and step <= args.warmup_steps:
                action = env.action_space.sample()
            else:
                obs_tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                with torch.no_grad():
                    logits = algorithm.networks.policy(obs_tensor)
                    action, _ = algorithm.networks.create_action_distributions(logits).sample()
                action = action[0].cpu().numpy().astype(np.float32)

            next_obs, reward, terminated, truncated, info = env.step(action)
            replay.add(obs, action, reward, next_obs, terminated or truncated)
            episode_return += float(reward)
            obs = next_obs

            for name, value in info["reward_components"].items():
                writer.add_scalar(f"reward/{name}", value, step)
            writer.add_scalar("episode/return_running", episode_return, step)

            if replay.size >= max(args.batch_size, args.warmup_steps) and step > args.warmup_steps:
                batch = replay.sample(args.batch_size, torch)
                if demonstration is not None:
                    states, targets = demonstration
                    indices = torch.randint(len(states), (args.batch_size,))
                    batch.update(bc_obs=states[indices], bc_act=targets[indices])
                algorithm_tb = algorithm.local_update(batch, step)
                if step % args.log_interval == 0:
                    for name, value in algorithm_tb.items():
                        writer.add_scalar(name, value, step)

            if terminated or truncated:
                writer.add_scalar("episode/return", episode_return, episode_index)
                writer.add_scalar("episode/length", env.step_count, episode_index)
                writer.add_scalar("episode/success", info["success"], episode_index)
                writer.add_scalar("episode/collision", info["collision"], episode_index)
                writer.add_scalar("episode/final_position_error_mm", 1000 * info["position_error_m"], episode_index)
                writer.add_scalar("episode/final_orientation_error_deg", info["orientation_error_deg"], episode_index)
                episode_index += 1
                episode_return = 0.0
                obs, _ = env.reset()

            if step % args.log_interval == 0:
                print(f"step={step} episodes={episode_index} replay={replay.size}", flush=True)
            if step % args.save_interval == 0:
                torch.save(algorithm.networks.state_dict(), output / f"checkpoint_{step}.pt")
                (output / "latest_checkpoint.txt").write_text(
                    str(output / f"checkpoint_{step}.pt"), encoding="utf-8")
                writer.flush()

        torch.save(algorithm.networks.state_dict(), output / "checkpoint_final.pt")
        if env.simple_baseline:
            results = evaluate_baseline(env, algorithm, torch, baseline_cases(env))
            (output / "policy_evaluation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
            print("Final policy evaluation:", sum(row["success"] for row in results), "/", len(results), flush=True)
            if env.residual_scale:
                held_out = evaluate_baseline(env, algorithm, torch, baseline_cases(env, (0.5, 1.75)))
                (output / "phase_evaluation.json").write_text(json.dumps(held_out, indent=2), encoding="utf-8")
                print("Held-out phase evaluation:", sum(row["success"] for row in held_out),
                      "/", len(held_out), flush=True)
        (output / "latest_checkpoint.txt").write_text(
            str(output / "checkpoint_final.pt"), encoding="utf-8")
    finally:
        writer.flush()
        if hasattr(writer, "close"):
            writer.close()
        env.close()


if __name__ == "__main__":
    main()
