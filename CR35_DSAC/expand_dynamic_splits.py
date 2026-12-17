"""Build disjoint scenario splits from collision- and wait-verified seed scenes."""

from pathlib import Path
import hashlib
import json

import numpy as np
import yaml

from cr35_env import make_cr35_env
from DSAC_train import load_timing_config
from generate_dynamic_splits import coarse_reference_collision
from scan_dynamic_scenarios import run_episode


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "dynamic_avoidance_v1"
COUNTS = {"train": 30, "validation": 50, "test": 0}
SPLIT_SEEDS = {"train": 20261214, "validation": 88173, "test": 99191}
MAX_ATTEMPTS = 3500


def signature(scenario):
    return (int(scenario["hole"]), tuple(round(float(v), 7) for v in scenario["base_m"]),
            round(float(scenario["yaw_deg"]), 7), round(float(scenario["phase_s"]), 7),
            tuple(float(v) for v in scenario["motion_axis"]),
            round(float(scenario["motion_amplitude_m"]), 7),
            round(float(scenario["motion_period_s"]), 7))


def within_region(scenario):
    base = np.asarray(scenario["base_m"], dtype=float)
    axis = np.asarray(scenario["motion_axis"], dtype=float)
    displacement = abs(float(scenario["motion_amplitude_m"])) * np.abs(axis)
    low, high = base - displacement, base + displacement
    requested_low = np.array([0.30, 0.30, 1.25])
    requested_high = np.array([1.30, 1.50, 1.45])
    return bool(np.all(low >= requested_low) and np.all(high <= requested_high))


def mutate(prototype, rng, split, scenario_id):
    scenario = dict(prototype["scenario"])
    base = np.asarray(scenario["base_m"], dtype=float)
    scenario["base_m"] = (base + rng.uniform([-0.035, -0.04, -0.008],
                                               [0.035, 0.04, 0.008])).round(5).tolist()
    scenario["yaw_deg"] = float(np.clip(scenario["yaw_deg"] + rng.uniform(-5, 5), -180, 0))
    scenario["motion_amplitude_m"] = float(scenario["motion_amplitude_m"] * rng.uniform(.95, 1.05))
    scenario["motion_period_s"] = float(scenario["motion_period_s"] * rng.uniform(.98, 1.02))
    scenario["phase_s"] = float((scenario["phase_s"] + rng.uniform(-0.12, 0.12))
                                % scenario["motion_period_s"])
    scenario["split"] = split
    scenario["scenario_id"] = int(scenario_id)
    scenario["profile_id"] = f"{split}_derived_from_{prototype['scenario'].get('profile_id', 'seed')}"
    return scenario


def verify_candidate(env, scenario, wait_lookahead):
    if not within_region(scenario):
        return None
    if not coarse_reference_collision(env, scenario, samples=40):
        return None
    zero = run_episode(env, scenario, zero_policy=True)
    if not zero["collision"]:
        return None
    expert = run_episode(env, scenario, zero_policy=False, lookahead=wait_lookahead)
    if not expert["success"] or expert["collision"]:
        return None
    return {"scenario": scenario, "zero_residual": zero, "rule_wait": expert}


def seed_rows():
    screened = json.loads((RUN / "scenario_screening_progress.json").read_text(encoding="utf-8"))
    seeds = {1: [], 2: []}
    for row in screened:
        scenario = row.get("scenario", {})
        if (row.get("zero_residual", {}).get("collision", False)
                and row.get("rule_wait", {}).get("success", False)
                and not row.get("rule_wait", {}).get("collision", True)):
            seeds[int(scenario["hole"])].append(row)
    for hole in (1, 2):
        if not seeds[hole]:
            raise RuntimeError(f"No verified rule-wait seed scenarios for hole{hole}")
    return seeds


def save_state(progress, seed_data, attempts, split, hole):
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "expanded_scenario_progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
    report = {
        "random_seeds": SPLIT_SEEDS,
        "attempts_per_cell": attempts,
        "current_split": split,
        "current_hole": hole,
        "accepted": {s: {str(h): len(rows[h]) for h in (1, 2)} for s, rows in progress.items()},
        "seed_pool_count": {str(h): len(rows) for h, rows in seed_data.items()},
        "generation_method": "independent bounded perturbations of previously collision- and wait-verified profiles",
    }
    (RUN / "expanded_scenario_progress_summary.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8")


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    screening = json.loads((RUN / "scenario_screening_progress.json").read_text(encoding="utf-8"))
    seeds = seed_rows()
    progress = {split: {1: [], 2: []} for split in ("train", "validation", "test")}
    used = set()
    source_counts = {split: 0 for split in progress}
    progress_path = RUN / "expanded_scenario_progress.json"
    if progress_path.exists():
        saved_progress = json.loads(progress_path.read_text(encoding="utf-8"))
        progress = {split: {hole: saved_progress[split][str(hole)] for hole in (1, 2)}
                    for split in progress}
        for split, holes in progress.items():
            for hole_rows in holes.values():
                for row in hole_rows:
                    used.add(signature(row["scenario"]))
    # Keep the previous validated samples in train only. Validation and test
    # are newly generated and share no exact scenario signatures.
    for hole in (1, 2):
        if progress["train"][hole]:
            continue
        for seed in seeds[hole]:
            scenario = seed["scenario"]
            key = signature(scenario)
            if key in used:
                continue
            if len(progress["train"][hole]) >= COUNTS["train"]:
                break
            row = {k: v for k, v in seed.items() if k != "coarse_collision"}
            row["split_id"] = "train"
            progress["train"][hole].append(row)
            used.add(key)
            source_counts["train"] += 1

    config = load_timing_config(ROOT / "config.yaml")
    config["baseline_progress_control"] = True
    config["human_velocity_observation"] = True
    frozen_config = yaml.safe_dump(config, sort_keys=False)
    (RUN / "verified_environment_config.yaml").write_text(frozen_config, encoding="utf-8")
    (RUN / "source_config_sha256.txt").write_text(
        hashlib.sha256((ROOT / "config.yaml").read_bytes()).hexdigest(), encoding="ascii")
    env = make_cr35_env(config, seed=404)
    attempts_total = 0
    try:
        next_scenario_id = max(row["scenario"]["scenario_id"] for pool in seeds.values()
                               for row in pool) + 1
        for split in ("train", "validation", "test"):
            for hole in (1, 2):
                rng = np.random.default_rng(SPLIT_SEEDS[split] + hole)
                prototypes = seeds[hole]
                accepted = progress[split][hole]
                attempts = 0
                # Explicit target avoids silently accepting smaller test sets.
                while len(accepted) < COUNTS[split]:
                    if attempts >= MAX_ATTEMPTS:
                        save_state(progress, seeds, attempts_total, split, hole)
                        raise RuntimeError(f"Insufficient verified {split} scenarios for hole{hole}: "
                                           f"{len(accepted)}/{COUNTS[split]} after {attempts} candidates")
                    prototype = prototypes[int(rng.integers(len(prototypes)))]
                    scenario = mutate(prototype, rng, split, next_scenario_id)
                    next_scenario_id += 1
                    key = signature(scenario)
                    attempts += 1
                    attempts_total += 1
                    if key in used or not within_region(scenario):
                        continue
                    if not coarse_reference_collision(env, scenario, samples=40):
                        continue
                    zero = run_episode(env, scenario, zero_policy=True)
                    if not zero["collision"] or zero.get("start_collision", False):
                        continue
                    expert = run_episode(env, scenario, zero_policy=False, lookahead=4)
                    if (not expert["success"] or expert["collision"]
                            or expert.get("start_collision", False)):
                        continue
                    row = {"scenario": scenario, "zero_residual": zero, "rule_wait": expert,
                           "split_id": split}
                    accepted.append(row)
                    used.add(key)
                    source_counts[split] += 1
                    if len(accepted) % 5 == 0:
                        save_state(progress, seeds, attempts_total, split, hole)
                        print(f"ACCEPT split={split} hole={hole} {len(accepted)}/{COUNTS[split]} "
                              f"attempts={attempts} scenario_id={scenario['scenario_id']}", flush=True)
                save_state(progress, seeds, attempts_total, split, hole)
    finally:
        env.close()

    # Ensure the new test/hole2 generator sees and avoids all existing test/hole1
    # signatures before it starts adding its separately generated scenes.
    (RUN / "test_scenarios.json").write_text(
        json.dumps([*progress["test"][1], *progress["test"][2]], indent=2), encoding="utf-8")
    for split, holes in progress.items():
        rows = [row for hole in (1, 2) for row in holes[hole]]
        if len(rows) != 2 * COUNTS[split]:
            raise RuntimeError(f"Split {split} has {len(rows)} rows")
        (RUN / f"{split}_scenarios.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    split_summary = {
        "random_seeds": SPLIT_SEEDS,
        "attempts_total": attempts_total,
        "counts": {split: {str(hole): len(holes[hole]) for hole in (1, 2)}
                   for split, holes in progress.items()},
        "all_scenarios_zero_residual_collision": True,
        "all_scenarios_rule_wait_success": True,
        "exact_scenario_overlap": False,
        "scenario_screen_sha256": hashlib.sha256(
            (RUN / "scenario_screening_progress.json").read_bytes()).hexdigest(),
        "test_manifest_sha256": hashlib.sha256((RUN / "test_scenarios.json").read_bytes()).hexdigest(),
        "policy_training_started": False,
    }
    (RUN / "split_summary.json").write_text(json.dumps(split_summary, indent=2), encoding="utf-8")
    print("SCENARIO SPLITS FROZEN", json.dumps(split_summary), flush=True)


if __name__ == "__main__":
    main()
