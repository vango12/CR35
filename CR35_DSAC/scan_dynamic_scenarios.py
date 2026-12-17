"""Find verified blocked-but-waitable scenarios and freeze split manifests."""

from pathlib import Path
import json
import math

import numpy as np

from cr35_env import make_cr35_env
from DSAC_train import load_timing_config


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "runs" / "dynamic_avoidance_v1"
CONFIG = load_timing_config(ROOT / "config.yaml")
CONFIG["baseline_progress_control"] = True

# Each template is inside the requested human region. Candidate phases are
# swept densely so split sizes come only from scenes that both baselines verify.
TEMPLATES = [
    dict(hole=1, base_m=[0.70, 0.85, 1.36], yaw_deg=-90,
         motion_axis=[0, 1, 0], motion_amplitude_m=0.45, motion_period_s=5.0),
    dict(hole=1, base_m=[0.80, 0.90, 1.36], yaw_deg=-180,
         motion_axis=[0, 1, 0], motion_amplitude_m=0.50, motion_period_s=6.0),
    dict(hole=1, base_m=[0.60, 0.50, 1.36], yaw_deg=-90,
         motion_axis=[1, 0, 0], motion_amplitude_m=0.08, motion_period_s=3.5),
    dict(hole=2, base_m=[0.70, 0.30, 1.36], yaw_deg=-90,
         motion_axis=[1, 0, 0], motion_amplitude_m=0.08, motion_period_s=3.5),
    dict(hole=2, base_m=[0.60, 0.30, 1.36], yaw_deg=-90,
         motion_axis=[1, 0, 0], motion_amplitude_m=0.08, motion_period_s=3.5),
    dict(hole=2, base_m=[0.70, 0.50, 1.36], yaw_deg=-180,
         motion_axis=[1, 0, 0], motion_amplitude_m=0.08, motion_period_s=3.5),
]
for template in TEMPLATES:
    template["phase_s"] = 0.0
    template["scenario_id"] = -1


def run_episode(env, scenario, zero_policy, lookahead=4):
    env.reset(options={"scenario": scenario, "hole": scenario["hole"]})
    min_distance = env.last_clearance
    waits = 0
    if env._is_collision():
        return {"success": False, "collision": True, "start_collision": True,
                "timeout": False, "steps": 0, "wait_or_reverse_steps": 0,
                "minimum_keypoint_distance_m": float(min_distance),
                "final_position_error_m": float(np.linalg.norm(
                    env.goal_position - env._robot_pose()[0])),
                "final_orientation_error_deg": None}
    for step in range(env.max_episode_steps):
        if zero_policy:
            gate = 1.0
        elif env.preview_reference_progress(1.0, lookahead=lookahead):
            gate = 1.0
        elif env.preview_reference_progress(0.0):
            gate = 0.0
        elif env.preview_reference_progress(-1.0):
            gate = -1.0
        else:
            gate = 0.0
        waits += gate != 1.0
        action = np.asarray([0.0] * 6 + [gate], dtype=np.float32)
        _, _, terminated, truncated, info = env.step(action)
        min_distance = min(min_distance, info["d_min_m"])
        if terminated or truncated:
            break
    return {
        "success": bool(info["success"]),
        "collision": bool(info["collision"]),
        "start_collision": False,
        "timeout": bool(truncated and not info["success"]),
        "steps": step + 1,
        "wait_or_reverse_steps": int(waits),
        "minimum_keypoint_distance_m": float(min_distance),
        "final_position_error_m": float(info["position_error_m"]),
        "final_orientation_error_deg": float(info["orientation_error_deg"]),
    }


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    env = make_cr35_env(CONFIG, seed=20261213)
    accepted = {split: {hole: [] for hole in (1, 2)}
                for split in ("train", "validation", "test")}
    scan_rows = []
    rng = np.random.default_rng(20261213)
    try:
        for template_id, template in enumerate(TEMPLATES):
            phases = np.linspace(0.0, template["motion_period_s"], 61, endpoint=False)
            rng.shuffle(phases)
            template_found = 0
            for phase in phases:
                scenario = {**template, "phase_s": float(phase), "scenario_id": len(scan_rows)}
                nominal = run_episode(env, scenario, zero_policy=True)
                expert = run_episode(env, scenario, zero_policy=False)
                row = {"scenario": scenario, "zero_residual": nominal, "rule_wait": expert}
                scan_rows.append(row)
                if nominal["collision"] and expert["success"] and not expert["collision"]:
                    template_found += 1
                    # Distribute unique phases from each family across splits.
                    target = {"train": 30, "validation": 15, "test": 50}
                    for split in ("train", "validation", "test"):
                        accepted[split][scenario["hole"]].append(row)
                        if len(accepted[split][scenario["hole"]]) >= target[split]:
                            break
                if all(all(len(accepted[s][h]) >= {"train": 30, "validation": 15, "test": 50}[s]
                           for h in (1, 2)) for s in accepted):
                    break
            hole_counts = {key: len(value[template["hole"]]) for key, value in accepted.items()}
            print(f"template={template_id} hole={template['hole']} feasible_blocked={template_found} "
                  f"splits={hole_counts}", flush=True)
            if all(all(len(accepted[s][h]) >= {"train": 30, "validation": 15, "test": 50}[s]
                       for h in (1, 2)) for s in accepted):
                break
    finally:
        env.close()

    (OUT / "scenario_scan.json").write_text(json.dumps(scan_rows, indent=2), encoding="utf-8")
    for split in accepted:
        rows = accepted[split]
        if any(len(rows[hole]) < {"train": 30, "validation": 15, "test": 50}[split]
               for hole in (1, 2)):
            raise RuntimeError(f"Insufficient verified blocked scenes for {split}: "
                               f"{ {hole: len(rows[hole]) for hole in rows} }")
        frozen = [row for hole in (1, 2) for row in rows[hole]]
        (OUT / f"{split}_scenarios.json").write_text(json.dumps(frozen, indent=2), encoding="utf-8")
    print("FROZEN", json.dumps({s: {h: len(v[h]) for h in v} for s, v in accepted.items()}), flush=True)


if __name__ == "__main__":
    main()
