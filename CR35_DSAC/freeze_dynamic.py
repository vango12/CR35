"""Merge the saved independent candidate streams and freeze the benchmark before fitting."""
import hashlib
import os
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from DSAC_train import load_timing_config
from cr35_env import make_cr35_env
from expand_dynamic_splits import signature, within_region

ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "runs" / "dynamic_avoidance_v1"
RUN = ROOT / "runs" / os.environ.get("CR35_TIMING_RUN", "dynamic_timing_v2")
SEEDS = [101, 202, 303]


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, data):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    RUN.mkdir(parents=True, exist_ok=True)
    if (RUN / "protocol.json").exists():
        raise RuntimeError("Existing frozen experiment. Choose a fresh directory.")
    progress = read(SOURCE / "expanded_scenario_progress.json")
    progress["test"]["2"] = read(SOURCE / "test_hole2_scenarios.json")
    cfg = load_timing_config(ROOT / "config.yaml")
    cfg.update(baseline_progress_control=True, human_velocity_observation=True,
               action_mode="reference_progress_joint_residual", action_dimension=7,
               observation_dimension=69, observation_delay_steps=[0], action_delay_steps=[0])
    save(RUN / "environment.json", cfg)
    env = make_cr35_env(cfg, seed=404)
    seen, ids, manifests = set(), set(), {}
    profiles = {}
    try:
        for split, n in (("train", 30), ("validation", 15), ("test", 50)):
            rows = []
            for hole in (1, 2):
                group = progress[split][str(hole)]
                assert len(group) == n, (split, hole, len(group))
                for row in group:
                    s = row["scenario"]
                    assert s["hole"] == hole and s["split"] == split and within_region(s)
                    assert s["scenario_id"] not in ids and signature(s) not in seen
                    seen.add(signature(s))
                    ids.add(s["scenario_id"])
                    shape = tuple(s["base_m"]) + (s["yaw_deg"], *s["motion_axis"],
                                                  s["motion_amplitude_m"], s["motion_period_s"])
                    assert profiles.setdefault(shape, split) == split
                    assert row["zero_residual"]["collision"] and row["zero_residual"]["steps"] > 0
                    assert row["rule_wait"]["success"] and not row["rule_wait"]["collision"]
                    obs, _ = env.reset(options={"scenario": s})
                    assert obs.shape == (69,) and np.isfinite(obs).all()
                    if env._is_collision():
                        raise RuntimeError(f"Initial collision in {s['scenario_id']}")
                    rows.append(s)
            path = RUN / (split + ".json")
            save(path, rows)
            manifests[split] = dict(count=len(rows), sha256=digest(path))
            print(split, manifests[split], flush=True)
        # Demonstrate the old and new phase semantics on the same clear initial state.
        old_cfg = dict(cfg, baseline_progress_control=False, human_velocity_observation=False,
                       observation_dimension=47, action_dimension=6)
        old = make_cr35_env(old_cfg, seed=404)
        try:
            old.reset(options={"hole": 1, "human_profile": 0})
            env.reset(options={"hole": 1, "human_profile": 0})
            old.step(np.zeros(6))
            env.step(np.zeros(7))
            hold = np.max(abs(env.joints - env.initial_joints))
            env.step(np.array([0.] * 6 + [1.]))
            moved = np.max(abs(env.joints - env.initial_joints))
            assert hold < 1e-8 and moved > .006
            save(RUN / "action_probe.json", dict(
                old_auto_advance_rad=float(np.max(abs(old.joints - old.initial_joints))),
                old_max_residual_rad=old.residual_scale, hold_rad=float(hold),
                resume_rad=float(moved), old_weights_compatible=False))
        finally:
            old.close()
    finally:
        env.close()
    save(RUN / "protocol.json", dict(
        frozen_at=datetime.now(timezone.utc).isoformat(), manifests=manifests,
        distinct_scenarios=len(seen), distinct_motion_profiles=len(profiles),
        environment_sha256=digest(RUN / "environment.json"),
        screening_seeds=dict(random_sweep=8675309, train_h2=20261216,
                             validation_h1=88174, validation_h2=88175, test_h1=99192, test_h2=99193),
        population="Blocked by nominal timing, feasible with 4-step rule. Perturbations share parent families.",
        seeds=SEEDS, validation_interval=5000, max_steps=30000, min_consecutive=3,
        success_floor=0.95, max_range=0.02, max_collisions=0, finite_required=True,
        selection="Prefer converged windows, then validation success, fewer collisions, fewer steps, latest step, lower seed. Exclude imitation.",
        acceptance=dict(n_min=100, blocked_min=50, overall=0.95, blocked=0.95, collisions=0),
        simulation_only=True))
    print("Frozen scenarios:", len(seen), "profiles:", len(profiles))


if __name__ == "__main__":
    main()
