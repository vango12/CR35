"""Verify recorded actions, state limits and delayed observations. Compute jerk by 1 ms differences."""

from run import (
    RESULT,
    LIMITS,
    DELAYS,
    selected,
    protocol,
    folder,
    read,
    sha,
    baseline_match,
    get_planner,
)
from cr35_ruckig_env import Task
from cr35_runtime.policy_inference import Policy
from cr35_env import _orientation_vector
from verify_results import write_csv
from pathlib import Path
import argparse
import json
import numpy as np


def verify_episode(path, env, pi, planner, group, delay, rec):
    sid = rec["scenario"]["scenario_id"]
    meta = read(path)
    limit = float(LIMITS[group])
    file = path.with_suffix(".npz")
    assert meta["trace_sha256"] == sha(file)
    assert (meta["scenario_id"], meta["delay_ms"], meta["mode"]) == (
        sid,
        delay,
        "pass_goal",
    )
    if group == "A":
        baseline_match(file)
    env.reset(options={"scenario": rec["scenario"]})
    planner.reset(env)
    with np.load(file) as data:
        samples = data["q_v_a_j"]
        q0 = data["initial_q"]
        obs = data["observations"]
        truth = data["truth_keypoints"]
        log = data["decision"]
        veto = json.loads(str(data["veto_json"]))
        np.testing.assert_array_equal(q0, env.joints)
        np.testing.assert_allclose(data["goal_pose"], planner.goal, atol=1.0e-12)
    n = len(samples)
    assert n == meta["samples"] and 0 < n <= 16000 and np.isfinite(samples).all()
    assert (len(log), 41) == log.shape and len(log) == meta["decisions"] == len(
        obs
    ) == (n + 99) // 100
    assert len(veto) == meta["vetoes"]
    q, v, a, raw = samples.transpose(1, 0, 2)
    changes = np.diff(
        samples[:, :3], axis=0, prepend=np.array([[q0, np.zeros(6), np.zeros(6)]])
    )
    jerk = changes[:, 2] / 0.001
    assert np.all(q >= env.lower_limits) and np.all(q <= env.upper_limits)
    assert np.all(abs(samples[:, 1:]) <= np.array([[1.0], [2.0], [limit]]) + 1.0e-8)
    assert np.all(
        abs(changes) <= np.array([[0.001], [0.002], [limit * 0.001]]) + 1.0e-9
    )
    starts = np.vstack([q0, q[99 : 100 * (len(log) - 1) : 100]])
    np.testing.assert_array_equal(log[:, 0], np.arange(len(log)) * 100)
    np.testing.assert_allclose(
        log[:, 17:23], starts + 0.03 * log[:, 3:9], atol=1.0e-12, rtol=0.0
    )
    np.testing.assert_allclose(
        log[:, 23:29], 0.15 * log[:, 3:9], atol=1.0e-12, rtol=0.0
    )
    np.testing.assert_allclose(
        log[:, 2], np.minimum(delay, log[:, 0]) / 1000, atol=1.0e-12
    )
    idx = np.maximum(0, np.arange(len(obs)) - delay // 100)
    xyz = truth[idx]
    vel = (xyz - truth[np.maximum(0, idx - 1)]) * 10.0
    np.testing.assert_allclose(
        obs[:, 18:39], np.clip(xyz.reshape(-1, 21) / 2.5, -1, 1), atol=2e-6
    )
    np.testing.assert_allclose(
        obs[:, 39:60], np.clip(vel.reshape(-1, 21) / 2.5, -1, 1), atol=2e-6
    )
    for i in {0, len(log) // 2, len(log) - 1}:
        np.testing.assert_allclose(pi(obs[i]), log[i, 3:9], atol=1e-6)
        env._set_robot_configuration(starts[i])
        gap, direction, _ = env._capsule_features(xyz[i])
        np.testing.assert_allclose(obs[i, 60:67], np.clip(gap / 2.5, -1, 1), atol=2e-6)
        np.testing.assert_allclose(obs[i, 67:88], direction.ravel(), atol=2e-6)
        state = (
            samples[i * 100 - 1, :3] if i else np.array([q0, np.zeros(6), np.zeros(6)])
        )
        track, stop, terminal, diag = planner.plan(state, log[i, 3:9], 3)
        np.testing.assert_allclose(diag, log[i, 9:35], atol=1.0e-10, rtol=0.0)
        np.testing.assert_allclose(stop[-1, 0], log[i, 35:], atol=1.0e-10, rtol=0.0)
        if log[i, 1] == 0:
            actual = samples[i * 100 : (i + 1) * 100]
            np.testing.assert_array_equal(track[: len(actual)], actual)
    env._set_robot_configuration(q[-1])
    pos, rot = env._robot_pose()
    mm = float(np.linalg.norm(pos - env.goal_position) * 1000.0)
    deg = float(
        np.rad2deg(np.linalg.norm(_orientation_vector(rot, env.goal_orientation)))
    )
    assert (
        abs(mm - meta["position_mm"]) < 1.0e-5
        and abs(deg - meta["orientation_deg"]) < 1.0e-5
    )
    if meta["success"]:
        assert (
            not meta["collision"]
            and mm <= 3.0
            and deg <= 2.0
            and abs(samples[-1, 1:3]).max() < 1.0e-7
        )
        assert (
            meta["switch_ms"] is not None
            and log[-1, 1] == 1
            and (not meta["must_bypass"] or meta["spatial"])
        )
    if group == "F":
        assert abs(raw).max() == 0 and abs(jerk).max() > 0
    return dict(
        group=group,
        max_jerk=LIMITS[group],
        delay_ms=delay,
        scenario_id=sid,
        hole=meta["hole"],
        kind=meta["kind"],
        success=int(meta["success"]),
        collision=int(meta["collision"]),
        outcome=meta["outcome"],
        duration_s=n / 1000,
        decision_count=len(log),
        samples=n,
        switch_ms=meta["switch_ms"],
        vetoes=len(veto),
        static_vetoes=sum(r[1] == "static" for r in veto),
        human_vetoes=sum(r[1] == "person" for r in veto),
        end_mm=mm,
        end_deg=deg,
        end_v=abs(v[-1]).max(),
        end_a=abs(a[-1]).max(),
        peak_v=abs(v).max(),
        peak_a=abs(a).max(),
        peak_jerk=abs(jerk).max(),
        rms_a=np.sqrt(np.mean(a * a)),
        rms_jerk=np.sqrt(np.mean(jerk * jerk)),
        integrated_jerk_sq=np.sum(jerk * jerk) * 0.001,
        max_delta_a=abs(changes[:, 2]).max(),
        ruckig_raw_jerk_peak=abs(raw).max(),
        min_capsule_mm=meta["min_capsule_mm"],
        trace_sha256=meta["trace_sha256"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULT)
    root = p.parse_args().out.resolve()
    assert protocol() == read(root / "protocol.json") and not read(root / "errors.json")
    cases = selected()[0]
    rows = []
    pi = Policy()
    env = Task()
    try:
        for g in LIMITS:
            planner = get_planner(g)
            for lag in DELAYS:
                for r in cases:
                    path = folder(root, g, lag) / f"{r['scenario']['scenario_id']}.json"
                    rows.append(verify_episode(path, env, pi, planner, g, lag, r))
                print(g, lag, len(rows), flush=True)
    finally:
        env.close()
    write_csv(root / "episodes.csv", rows)
    print("PASS", len(rows), sum(r["samples"] for r in rows), "samples")
