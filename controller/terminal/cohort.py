"""Select before looking at any new results. Replay the original linear execution on a 1 ms grid."""

import csv
import hashlib
import json
import os
import sys
from pathlib import Path

for key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ[key] = "1"
ROOT = Path(__file__).resolve().parents[2]
DSAC = ROOT / "CR35_DSAC"
OUT = DSAC / "runs" / "frozen20"
FORMAL = DSAC / "runs" / "joint_delta_avoidance_v1" / "formal"
ORIGINAL = FORMAL / "long500k/run/validation/020000/episodes.csv"
SCENES = FORMAL / "v5/data/validation.json"
sys.path[:0] = [str(DSAC), str(ROOT)]
import numpy as np
from cr35_runtime.policy_inference import BASELINE, BASELINE_SHA, CONTRACT


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def selected():
    if sha(BASELINE) != BASELINE_SHA:
        raise ValueError("changed checkpoint")
    protocol = json.loads((DSAC / "runs/ruckig_comparison/A/protocol.json").read_text())
    if (protocol["validation"], protocol["contract"], protocol["model"]) != (
        sha(SCENES),
        sha(CONTRACT),
        sha(BASELINE),
    ):
        raise ValueError("historical validation data mismatch")
    with ORIGINAL.open(encoding="utf-8-sig") as f:
        pool = [
            r
            for r in csv.DictReader(f)
            if r["success"] == "True" and r["collision"] == "False"
        ]
    if len(pool) != 123:
        raise ValueError("expected the original 123 successful validation episodes")
    chosen = []
    for hole in ("1", "2"):
        for kind in ("far", "approach", "reach", "translate", "persistent"):
            eligible = [r for r in pool if r["hole"] == hole and r["kind"] == kind]
            rank = lambda r: hashlib.sha256(
                ("frozen20-v1/" + r["scenario_id"]).encode()
            ).hexdigest()
            chosen.extend(sorted(eligible, key=rank)[:2])
    if len({i["family"] for i in chosen}) != 20:
        raise ValueError("unbalanced cohort or duplicate families")
    rows = {
        r["scenario"]["scenario_id"]: r
        for r in json.loads(SCENES.read_text(encoding="utf8"))
    }
    cases = [rows[int(r["scenario_id"])] for r in chosen]
    for rec, r in zip(cases, chosen):
        s = rec["scenario"]
        if s["split"] != "validation" or s["family"] != r["family"]:
            raise ValueError("wrong split or scenario")
    return cases, chosen


def manifest():
    cases, chosen = selected()
    return dict(
        selection="two smallest SHA256(frozen20-v1/<id>) per hole and motion kind among 123 successes",
        actor=sha(BASELINE),
        contract=sha(CONTRACT),
        validation=sha(SCENES),
        source_csv=sha(ORIGINAL),
        dt_s=0.001,
        control_hz=10,
        max_decisions=160,
        beta=[0.0, 0.5],
        terminal=[False, True],
        delay_ms=[0, 100, 200],
        noise_m=0,
        limits=[1.0, 2.0, 10.0],
        cases=[
            dict(
                scenario_id=int(r["scenario_id"]),
                hole=int(r["hole"]),
                kind=r["kind"],
                must_bypass=r["must_bypass"] == "True",
                seconds=float(r["seconds"]),
                target_pose=c["scenario"]["target_pose"],
            )
            for c, r in zip(cases, chosen)
        ],
    )


def replay_original():
    from evaluate_ruckig import setup, evaluate, verify

    verify()
    folder = OUT / "linear"
    folder.mkdir(exist_ok=True)
    setup("A_dense", BASELINE)
    import evaluate_ruckig as ev

    cases, chosen = selected()
    ev.TRACE_IDS = {int(r["scenario_id"]) for r in chosen}
    try:
        for rec, r in zip(cases, chosen):
            row = evaluate(rec, folder)
            if (
                not row["success"]
                or row["collision"]
                or row["steps"] != int(r["steps"])
                or abs(row["position_mm"] - float(r["position_mm"])) > 1e-5
            ):
                raise RuntimeError(f"linear replay failed {r['scenario_id']}")
            print(row["scenario_id"], row["seconds"], flush=True)
    finally:
        ev.ENV.close()
    print("PASS 20 original successes", flush=True)


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    file = OUT / "cohort.json"
    spec = manifest()
    if file.exists():
        if spec != json.loads(file.read_text()):
            raise ValueError("cohort changed")
    else:
        file.write_text(json.dumps(spec, indent=2))
    print([r["scenario_id"] for r in spec["cases"]], flush=True)
    replay_original()
