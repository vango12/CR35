"""Generate train/validation/test scenarios and verify both reference policies."""

import json
import hashlib
from pathlib import Path

import numpy as np
import yaml

from cr35_env import make_cr35_env
from DSAC_train import load_timing_config
from scan_dynamic_scenarios import run_episode


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "dynamic_avoidance_v1"
TARGETS = {"train": 30, "validation": 15, "test": 50}


def sample_profile(rng, split, hole, profile_index):
    # Keep the entire swept torso base inside the user's specified workspace.
    axis = np.eye(3)[int(rng.integers(2))]
    amplitude = float(rng.uniform(0.08, 0.32))
    margin = amplitude + 0.03
    center_low = np.array([0.30, 0.30, 1.25])
    center_high = np.array([1.30, 1.50, 1.45])
    for axis_index in range(2):
        center_low[axis_index] += amplitude * axis[axis_index] + margin * (1-axis[axis_index])
        center_high[axis_index] -= amplitude * axis[axis_index] + margin * (1-axis[axis_index])
    base = rng.uniform(center_low, center_high)
    yaw = float(rng.choice([-180, -150, -120, -90, -60, -30, 0]))
    period = float(rng.uniform(3.5, 6.0))
    return {
        "scenario_id": -1, "split": split, "hole": int(hole),
        "base_m": base.round(4).tolist(), "yaw_deg": yaw,
        "phase_s": 0.0, "motion_axis": axis.tolist(),
        "motion_amplitude_m": amplitude, "motion_period_s": period,
        "profile_id": f"{split}_h{hole}_p{profile_index}",
    }


def coarse_reference_collision(env, scenario, samples=32):
    """Use exact collision checks at 32 points to screen the reference first."""
    env.reset(options={"scenario": scenario, "hole": int(scenario["hole"])})
    start = env.initial_joints.copy()
    goal = env.reference_goals[int(scenario["hole"])]
    collision = False
    for index in range(1, samples + 1):
        alpha = index / samples
        env._set_robot_configuration(start + alpha * (goal - start))
        t = float(scenario["phase_s"]) + alpha * env.reference_step_count(scenario["hole"]) / env.control_hz
        env._set_human_pose(t, env.human_base_position)
        if env._is_collision():
            collision = True
            break
    return collision


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(8675309)
    config = load_timing_config(ROOT / "config.yaml")
    config["baseline_progress_control"] = True
    config_text = yaml.safe_dump(config, sort_keys=False)
    (OUT / "verified_environment_config.yaml").write_text(config_text, encoding="utf-8")
    source_hash = hashlib.sha256((ROOT / "config.yaml").read_bytes()).hexdigest()
    (OUT / "source_config_sha256.txt").write_text(source_hash, encoding="ascii")
    env = make_cr35_env(config, seed=8675309)
    frozen = {split: {hole: [] for hole in (1, 2)} for split in TARGETS}
    all_attempts = []
    scenario_id = 0
    try:
        for split in ("train", "validation", "test"):
            for hole in (1, 2):
                profile_index = 0
                target = TARGETS[split]
                attempt_limit = 300
                while len(frozen[split][hole]) < target and profile_index < attempt_limit:
                    profile = sample_profile(rng, split, hole, profile_index)
                    phases = list(rng.uniform(0, profile["motion_period_s"], 12))
                    rng.shuffle(phases)
                    for phase in phases:
                        profile["scenario_id"] = scenario_id
                        profile["phase_s"] = float(phase)
                        scenario = dict(profile)
                        coarse_hit = coarse_reference_collision(env, scenario)
                        candidate = {"scenario": scenario, "coarse_collision": coarse_hit}
                        if coarse_hit:
                            zero = run_episode(env, scenario, zero_policy=True)
                            candidate["zero_residual"] = zero
                        if coarse_hit and candidate["zero_residual"]["collision"]:
                            expert = run_episode(env, scenario, zero_policy=False)
                            candidate["rule_wait"] = expert
                            if (expert["success"] and not expert["collision"]
                                    and not expert["start_collision"]):
                                frozen[split][hole].append(candidate)
                        all_attempts.append(candidate)
                        scenario_id += 1
                        if scenario_id % 25 == 0:
                            (OUT / "scenario_screening_progress.json").write_text(
                                json.dumps(all_attempts, indent=2), encoding="utf-8")
                            print(f"screened={scenario_id} {split}/hole{hole} "
                                  f"accepted={len(frozen[split][hole])}/{target}", flush=True)
                        if len(frozen[split][hole]) >= target:
                            break
                    profile_index += 1
                if len(frozen[split][hole]) < target:
                    raise RuntimeError(f"Could not construct {target} validated {split} scenarios for hole{hole}, "
                                       f"found {len(frozen[split][hole])}")
    finally:
        env.close()
    # Check exact scenario signatures never cross split boundaries.
    signatures = {}
    for split, holes in frozen.items():
        for hole, rows in holes.items():
            for row in rows:
                scenario = row["scenario"]
                signature = (scenario["hole"], tuple(scenario["base_m"]), scenario["yaw_deg"],
                             scenario["phase_s"], tuple(scenario["motion_axis"]),
                             scenario["motion_amplitude_m"], scenario["motion_period_s"])
                if signature in signatures:
                    raise RuntimeError(f"Scenario duplicated across splits: {signatures[signature]} and {split}")
                signatures[signature] = split
    for split in TARGETS:
        rows = [row for hole in (1, 2) for row in frozen[split][hole]]
        (OUT / f"{split}_scenarios.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (OUT / "scenario_screening.json").write_text(json.dumps(all_attempts, indent=2), encoding="utf-8")
    print("FROZEN", json.dumps({s: {h: len(v[h]) for h in v} for s, v in frozen.items()}), flush=True)


if __name__ == "__main__":
    main()
