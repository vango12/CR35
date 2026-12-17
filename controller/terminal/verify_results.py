"""Audit paired runs, including every 1 ms command, delayed skeleton and final TCP."""

from cohort import OUT, DSAC, ROOT, manifest, sha, selected
from planner import MODES, DLL, URDF, DT
from cr35_ruckig_env import Task, read
from cr35_env import _orientation_vector
from cr35_runtime.policy_inference import Policy
from pathlib import Path
from statistics import mean
import csv
import json
import argparse
import numpy as np


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def check(env, policy, folder, scenario, mode, lag):
    sid = scenario["scenario_id"]
    row = read(folder / f"{sid}.json")
    path = folder / f"{sid}.npz"
    digest = sha(path)
    env.reset(options={"scenario": scenario})
    with np.load(path) as z:
        lin = mode == "linear"
        a = z["controller_q_v_a_j" if lin else "q_v_a_j"]
        q0 = z["initial_joints" if lin else "initial_q"]
        np.testing.assert_array_equal(q0, env.joints)
        np.testing.assert_allclose(
            z["goal_pose"], np.r_[env.goal_position, env.goal_orientation], atol=1e-7
        )
        if lin:
            truth = z["human_keypoints"][:-1]
            obs = z["observations"][:-1]
            u = z["actions"]
            if lag == 0:
                assert row["success"]
            assert row["sweep_checks"] == len(a)
        else:
            assert row["trace_sha256"] == digest
            assert (row["mode"], row["delay_ms"], row["scenario_id"]) == (
                mode,
                lag,
                sid,
            )
            truth = z["truth_keypoints"]
            obs = z["observations"]
            log = z["decision"]
            u = log[:, 3:9]
            assert len(log) == row["decisions"] and len(a) == row["samples"]
            np.testing.assert_array_equal(log[:, 0], np.arange(len(obs)) * 100)
            starts = np.vstack([q0, a[99 : 100 * (len(obs) - 1) : 100, 0]])
            np.testing.assert_allclose(
                log[:, 17:23], starts + 0.03 * u, rtol=0.0, atol=1e-12
            )
            np.testing.assert_allclose(
                log[:, 23:29], 0.15 * u if mode.startswith("pass") else 0.0, atol=1e-12
            )
            np.testing.assert_allclose(
                log[:, 2], np.minimum(log[:, 0], lag) / 1000, atol=1.0e-10
            )
            if row["success"]:
                assert abs(a[-1, 1:3]).max() < 1e-7 and not row["collision"]
                if mode.endswith("goal"):
                    assert row["switch_ms"] is not None and log[-1, 1] == 1
                if row["must_bypass"]:
                    assert row["spatial"]
            if row["switch_ms"] is not None:
                assert log[round(row["switch_ms"] / 100), 15] == 1
            assert np.all(a[:, 0] >= env.lower_limits) and np.all(
                a[:, 0] <= env.upper_limits
            )
            assert np.all(abs(a[:, 1:]) <= np.array([[1], [2], [10]]) + 1.0e-8)
            changes = np.diff(
                a[:, :3], axis=0, prepend=np.array([[q0, np.zeros(6), np.zeros(6)]])
            )
            assert np.all(abs(changes) <= np.array([[0.001], [0.002], [0.01]]) + 1.0e-8)
            if mode == "zero" and lag == 0:
                original = read(DSAC / "runs/ruckig_comparison/B" / f"{sid}.json")
                assert (
                    original["steps"] == len(log)
                    and original["collision_type"] == row["contact"]
                )
        assert np.isfinite(a).all() and a.shape == (len(a), 4, 6)
        indices = np.maximum(0, np.arange(len(obs)) - lag // 100)
        keypoints = truth[indices]
        vel = (keypoints - truth[np.maximum(indices - 1, 0)]) * 10
        np.testing.assert_allclose(
            obs[:, 18:39], np.clip(keypoints.reshape(-1, 21) / 2.5, -1, 1), atol=2.0e-6
        )
        np.testing.assert_allclose(
            obs[:, 39:60], np.clip(vel.reshape(-1, 21) / 2.5, -1, 1), atol=2.0e-6
        )
        # Re-infer from several individual recorded observations, including the last one.
        for i in {0, len(obs) // 2, len(obs) - 1}:
            np.testing.assert_allclose(u[i], policy(obs[i]), atol=1.0e-6)
        env._set_robot_configuration(a[-1, 0])
        pos, quat = env._robot_pose()
        mm = 1000 * np.linalg.norm(pos - env.goal_position)
        deg = np.rad2deg(
            np.linalg.norm(_orientation_vector(quat, env.goal_orientation))
        )
        assert abs(mm - row["position_mm"]) < 1e-5
        if not lin:
            assert abs(deg - row["orientation_deg"]) < 1.0e-5
        if row["success"]:
            assert mm <= 3 and deg <= 2
        rms = np.sqrt(np.mean(a[:, 1:] ** 2, axis=(0, 2)))
        peak = np.max(abs(a[:, 1:]), axis=(0, 2))
        if not lin:
            np.testing.assert_allclose(rms[1:], [row["rms_a"], row["rms_jerk"]])
            np.testing.assert_allclose(
                peak, [row["peak_v"], row["peak_a"], row["peak_jerk"]]
            )
        end_v = float(abs(a[-1, 1]).max())
        end_a = float(abs(a[-1, 2]).max())
    return dict(
        mode=mode,
        delay_ms=lag,
        scenario_id=sid,
        hole=scenario["hole"],
        kind=scenario["kind"],
        must_bypass=scenario["must_bypass"],
        success=row["success"],
        collision=row["collision"],
        outcome=row.get(
            "outcome",
            "success" if row["success"] else row.get("collision_type") or "timeout",
        ),
        samples=len(a),
        elapsed_s=len(a) * DT,
        switch_ms=row.get("switch_ms"),
        vetoes=row.get("vetoes", 0),
        final_position_mm=mm,
        final_orientation_deg=deg,
        end_v=end_v,
        end_a=end_a,
        peak_v=peak[0],
        peak_a=peak[1],
        peak_jerk=peak[2],
        rms_a=rms[1],
        rms_jerk=rms[2],
        squared_jerk_integral=float((a[:, 3] ** 2).sum() * DT),
        min_capsule_mm=(
            row.get("min_capsule_mm") if not lin else row["min_capsule_m"] * 1000
        ),
        trace=str(path.relative_to(OUT)) if OUT in path.parents else str(path),
        sha256=digest,
    )


def report(root, rows):
    write_csv(root / "episodes.csv", rows)
    modes = ("linear",) + MODES
    groups = {
        (mode, lag): {
            r["scenario_id"]: r
            for r in rows
            if r["mode"] == mode and r["delay_ms"] == lag
        }
        for mode in modes
        for lag in (0, 100, 200)
    }
    metrics = []
    for (mode, lag), group in groups.items():
        assert len(group) == 20
        g = list(group.values())
        good = [r for r in g if r["success"]]
        avg = lambda k: mean(float(r[k]) for r in good) if good else None
        metrics.append(
            dict(
                mode=mode,
                delay_ms=lag,
                n=20,
                successes=len(good),
                success_pct=len(good) * 5,
                collisions=sum(r["collision"] for r in g),
                collision_pct=5 * sum(r["collision"] for r in g),
                timeouts=sum(r["outcome"] == "timeout" for r in g),
                mean_s=avg("elapsed_s"),
                mean_mm=avg("final_position_mm"),
                mean_deg=avg("final_orientation_deg"),
                mean_rms_a=avg("rms_a"),
                mean_rms_jerk=avg("rms_jerk"),
                mean_sq_jerk_int=avg("squared_jerk_integral"),
                peak_v=max(r["peak_v"] for r in g),
                peak_a=max(r["peak_a"] for r in g),
                peak_jerk=max(r["peak_jerk"] for r in g),
                vetoes=sum(r["vetoes"] for r in g),
                bypass_success=sum(r["must_bypass"] for r in good),
            )
        )
    write_csv(root / "summary.csv", metrics)
    pairs = []

    def compare(a, b):
        x, y = groups[a], groups[b]
        ids = [sid for sid in x if x[sid]["success"] and y[sid]["success"]]
        r = dict(
            first=a[0],
            first_delay=a[1],
            second=b[0],
            second_delay=b[1],
            common=len(ids),
            lost=" ".join(str(i) for i in x if x[i]["success"] and not y[i]["success"]),
            gained=" ".join(
                str(i) for i in x if not x[i]["success"] and y[i]["success"]
            ),
        )
        for k in [
            "elapsed_s",
            "rms_a",
            "rms_jerk",
            "squared_jerk_integral",
            "final_position_mm",
        ]:
            xx = np.array([x[i][k] for i in ids], dtype=float)
            yy = np.array([y[i][k] for i in ids], dtype=float)
            r["first_" + k] = xx.mean()
            r["second_" + k] = yy.mean()
            r["delta_" + k] = (yy - xx).mean()
        r["faster_count"] = sum(y[i]["elapsed_s"] < x[i]["elapsed_s"] for i in ids)
        pairs.append(r)

    for lag in (0, 100, 200):
        for a, b in [
            ("zero", "pass"),
            ("zero", "zero_goal"),
            ("pass", "pass_goal"),
            ("zero_goal", "pass_goal"),
            ("zero", "pass_goal"),
        ]:
            compare((a, lag), (b, lag))
    for m in modes:
        for lag in (100, 200):
            compare((m, 0), (m, lag))
    write_csv(root / "paired.csv", pairs)
    print("PASS", len(rows), "episodes", sum(r["samples"] for r in rows), "ticks")
    print("Ruckig only", sum(r["samples"] for r in rows if r["mode"] != "linear"))
    for r in metrics:
        print(
            r["mode"],
            r["delay_ms"],
            r["successes"],
            r["collisions"],
            round(r["mean_s"], 4),
            round(r["mean_rms_a"], 4),
            round(r["mean_rms_jerk"], 4),
        )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=OUT / "factorial")
    args = p.parse_args()
    root = args.root.resolve()
    protocol = read(root / "protocol.json")
    hashes = protocol.pop("sources")
    if protocol != manifest():
        raise ValueError("different cohort")
    for path in [
        DLL,
        URDF,
        ROOT / "cr35_runtime/policy_inference.py",
        DSAC / "cr35_env.py",
    ] + [
        Path(__file__).with_name(n)
        for n in ["planner.py", "experiment.py", "cohort.py", "terminal_controller.cpp"]
    ]:
        if hashes[path.name] != sha(path):
            raise ValueError(f"changed {path}")
    policy = Policy()
    env = Task()
    rows = []
    try:
        cases, _ = selected()
        for lag in [0, 100, 200]:
            for m in ("linear",) + MODES:
                folder = (
                    (OUT / ("linear" if lag == 0 else f"linear_{lag}"))
                    if m == "linear"
                    else root / f"{m}_{lag}"
                )
                for rec in cases:
                    rows.append(check(env, policy, folder, rec["scenario"], m, lag))
                print("checked", lag, m, flush=True)
    finally:
        env.close()
    report(root, rows)


if __name__ == "__main__":
    main()
