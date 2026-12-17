"""Independently generate the frozen test scenarios for hole2."""

import json
from pathlib import Path

import numpy as np

from cr35_env import make_cr35_env
from DSAC_train import load_timing_config
from expand_dynamic_splits import mutate, seed_rows, within_region
from generate_dynamic_splits import coarse_reference_collision
from scan_dynamic_scenarios import run_episode


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "dynamic_avoidance_v1"
OUTPUT = RUN / "test_hole2_scenarios.json"


def main():
    rng = np.random.default_rng(99193)
    prototypes = seed_rows()[2]
    if not prototypes:
        raise RuntimeError("No previously verified hole2 seed trajectories")
    config = load_timing_config(ROOT / "config.yaml")
    config["baseline_progress_control"] = True
    config["human_velocity_observation"] = True
    env = make_cr35_env(config, seed=99193)
    occupied = set()
    for path in (RUN / "train_scenarios.json", RUN / "validation_scenarios.json",
                 RUN / "test_scenarios.json", RUN / "test_hole1_scenarios.json",
                 RUN / "expanded_scenario_progress.json"):
        if path.exists():
            raw_rows = json.loads(path.read_text(encoding="utf-8"))
            if path.name == "expanded_scenario_progress.json":
                raw_rows = [row for split in raw_rows.values()
                            for hole_rows in split.values() for row in hole_rows]
            for row in raw_rows:
                scenario = row["scenario"]
                occupied.add((int(scenario["hole"]), tuple(scenario["base_m"]),
                              float(scenario["yaw_deg"]), float(scenario["phase_s"]),
                              tuple(scenario["motion_axis"]),
                              float(scenario["motion_amplitude_m"]),
                              float(scenario["motion_period_s"])))
    results = []
    attempts = 0
    try:
        while len(results) < 50 and attempts < 5000:
            prototype = prototypes[int(rng.integers(len(prototypes)))]
            scenario = mutate(prototype, rng, "test", 100000 + attempts)
            scenario["hole"] = 2
            scenario["scenario_id"] = 100000 + attempts
            attempts += 1
            signature = (int(scenario["hole"]), tuple(scenario["base_m"]),
                         float(scenario["yaw_deg"]), float(scenario["phase_s"]),
                         tuple(scenario["motion_axis"]), float(scenario["motion_amplitude_m"]),
                         float(scenario["motion_period_s"]))
            if signature in occupied:
                continue
            if not within_region(scenario) or not coarse_reference_collision(env, scenario, 40):
                continue
            zero = run_episode(env, scenario, zero_policy=True)
            if not zero["collision"] or zero.get("start_collision", False):
                continue
            expert = run_episode(env, scenario, zero_policy=False, lookahead=4)
            if (not expert["success"] or expert["collision"]
                    or expert.get("start_collision", False)):
                continue
            results.append({"scenario": scenario, "zero_residual": zero,
                            "rule_wait": expert, "split_id": "test"})
            occupied.add(signature)
            if len(results) % 5 == 0:
                OUTPUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
                print(f"test/hole2 accepted={len(results)}/50 attempts={attempts}", flush=True)
    finally:
        env.close()
    if len(results) != 50:
        OUTPUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
        raise RuntimeError(f"Only {len(results)}/50 test hole2 scenarios passed strict verification")
    OUTPUT.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("HOLE2 TEST FROZEN", len(results), "attempts", attempts, flush=True)


if __name__ == "__main__":
    main()
