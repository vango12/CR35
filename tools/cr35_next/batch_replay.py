"""Reproduce all frozen E decisions/verdicts through the shared C++ core."""

import argparse
from pathlib import Path
import sys
import numpy as np

HERE = Path(__file__).resolve()
ROOT = HERE.parents[2]
sys.path[:0] = [
    str(ROOT / "controller/terminal"),
    str(ROOT / "controller/terminal/jerk_sweep"),
    str(ROOT),
]
from cohort import selected
from run import RESULT, folder, read, sha
from baseline import verify_archive
from replay_core import Core, CORE
from cr35_ruckig_env import Task


def run_case(env, core, scenario, delay, file):
    meta = read(file.with_suffix(".json"))
    sid = int(scenario["scenario_id"])
    if sha(file) != meta["trace_sha256"]:
        raise ValueError("baseline trace hash mismatch")
    env.reset(options={"scenario": scenario})
    core.reset(env)
    with np.load(file) as z:
        expected = z["q_v_a_j"]
        log = z["decision"]
        initial = z["initial_q"]
        goal = z["goal_pose"]
    if len(expected) != meta["samples"] or len(log) != meta["decisions"]:
        raise AssertionError("saved count mismatch")
    np.testing.assert_array_equal(core.goal, goal)
    q = np.r_[initial, np.zeros(12)].reshape(3, 6)
    cursor = 0
    output = []
    for i, row in enumerate(log):
        if int(row[0]) != cursor:
            raise AssertionError("decision timestamp mismatch")
        human = env._human_keypoints()
        env._set_robot_configuration(q[0])
        state = q.copy()
        feedback = np.array([q[0], q[1], q[2]])
        proposal = core.preview(i + 1, state, feedback, row[3:9])
        np.testing.assert_allclose(proposal["diag"], row[9:35], rtol=0, atol=1e-12)
        n = min(100, len(expected) - cursor)
        expected_block = expected[cursor : cursor + n]
        phase = int(row[1])
        if phase == 0:
            block = core.resolve(i + 1, False)
        elif phase == 1:
            block = core.resolve(i + 1, False)
        elif phase == 2:
            block = core.resolve(i + 1, True)
        else:
            raise ValueError("unknown saved phase")
        if block["phase"] != phase:
            raise AssertionError("phase mismatch")
        if block["count"] < n or (
            phase == 1 and meta["outcome"] == "success" and block["count"] != n
        ):
            raise AssertionError(
                f'{sid} decision {i} phase={phase}: block count {block["count"]} != prefix {n}'
            )
        actual = block["samples"][:n]
        if not np.array_equal(actual, expected_block):
            diff = np.max(np.abs(actual - expected_block), axis=(0, 2))
            raise AssertionError(
                f'{meta["scenario_id"]} decision {i}, channel max errors {diff}'
            )
        for sample in actual:
            out = core.tick(q)
            if not np.array_equal(out, sample):
                raise AssertionError("cursor sample differs from approved block")
            q = out[:3].copy()
        output.append(actual)
        cursor += n
        if n < block["count"]:
            if not meta["collision"] or cursor != len(expected):
                raise AssertionError(f"{sid} truncated without terminal contact")
            break
    replay = np.concatenate(output)
    np.testing.assert_array_equal(replay, expected)
    return dict(
        scenario_id=meta["scenario_id"],
        delay_ms=delay,
        decisions=len(log),
        samples=len(replay),
        outcome=meta["outcome"],
        same_actions=True,
        same_verdicts=True,
        q_dq_ddq_jerk_bitwise_equal=True,
    )


def main(output):
    archive = verify_archive()
    assert len(archive["protocol"]["cases"]) == 20 and archive["runtime_jerk"] == 100.0
    cases = selected()[0]
    dlls = list(CORE.glob("01_*/Release/cr35_next.dll"))
    if len(dlls) != 1:
        raise RuntimeError(f"expected one DLL, found {dlls}")
    env = Task()
    rows = []
    try:
        core = Core(dlls[0], env.joints.copy())
        for lag in (0, 100, 200):
            for record in cases:
                file = (
                    folder(RESULT, "E", lag)
                    / f"{record['scenario']['scenario_id']}.npz"
                )
                row = run_case(env, core, record["scenario"], lag, file)
                rows.append(row)
                print(lag, row["scenario_id"], row["samples"], flush=True)
        core.close()
    finally:
        env.close()
    output.parent.mkdir(exist_ok=True, parents=True)
    import csv

    with output.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)
    print("PASS", len(rows), sum(r["samples"] for r in rows), "sample comparisons")


if __name__ == "__main__":
    out = (
        Path(sys.argv[1])
        if len(sys.argv) > 1
        else Path("CR35_DSAC/runs/cr35_next/01/batch_comparison.csv")
    )
    main(out)
