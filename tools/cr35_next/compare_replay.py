"""Compare all shared-core E reruns with the frozen Python/C++ E baseline."""

from baseline import verify_archive
from cohort import OUT
from pathlib import Path
import hashlib
import json
import numpy as np
import csv
import sys

base = OUT / "E"
replay = Path(sys.argv[1]).resolve()
summary = []
channels = ("position", "velocity", "acceleration", "raw_jerk")
for lag in (0, 100, 200):
    for oldjson in sorted((base / f"pass_goal_{lag}").glob("*.json")):
        sid = oldjson.stem
        ajson = json.loads(oldjson.read_text())
        bfile = replay / str(lag) / f"{sid}.npz"
        bjson = json.loads(bfile.with_suffix(".json").read_text())
        with np.load(oldjson.with_suffix(".npz")) as a, np.load(bfile) as b:
            for key in (
                "observations",
                "decision",
                "truth_keypoints",
                "goal_pose",
                "link_xyz",
            ):
                if not np.array_equal(a[key], b[key]):
                    delta = np.max(np.abs(a[key].astype(float) - b[key].astype(float)))
                    raise AssertionError(f"{lag} {sid} {key} differs {delta}")
            x = a["q_v_a_j"]
            y = b["q_v_a_j"]
            if x.shape != y.shape:
                raise AssertionError(f"{lag} {sid} count differs {len(x)} vs {len(y)}")
            errs = np.max(np.abs(x - y), axis=(0, 2))
            if not np.array_equal(x, y):
                raise AssertionError(
                    f"{lag} {sid} reference q,dq,ddq,jerk differs {errs}"
                )
        for key in (
            "success",
            "collision",
            "contact",
            "outcome",
            "samples",
            "decisions",
            "switch_ms",
            "vetoes",
        ):
            if ajson[key] != bjson[key]:
                raise AssertionError(f"{lag} {sid} {key}: {ajson[key]} vs {bjson[key]}")
        for key in (
            "position_mm",
            "orientation_deg",
            "final_v",
            "final_a",
            "min_capsule_mm",
            "peak_v",
            "peak_a",
            "peak_jerk",
            "rms_a",
            "rms_jerk",
        ):
            if ajson[key] != bjson[key]:
                raise AssertionError(f"{lag} {sid} {key}: {ajson[key]} vs {bjson[key]}")
        summary.append(
            dict(
                delay_ms=lag,
                scenario_id=int(sid),
                samples=len(x),
                outcome=bjson["outcome"],
                position_equal=True,
                velocity_equal=True,
                acceleration_equal=True,
                jerk_equal=True,
                decision_equal=True,
                observation_equal=True,
                event_equal=True,
                q_max_error=float(errs[0]),
                dq_max_error=float(errs[1]),
                ddq_max_error=float(errs[2]),
                raw_jerk_max_error=float(errs[3]),
            )
        )
out = replay / "replay_comparison.csv"
with out.open("w", encoding="utf-8-sig", newline="") as f:
    w = csv.DictWriter(f, fieldnames=summary[0].keys())
    w.writeheader()
    w.writerows(summary)
print("PASS", len(summary), "episodes", sum(r["samples"] for r in summary), "samples")
print(
    "All six-axis q/dq/ddq/jerk arrays, DSAC actions, observations, outcomes, collision types, switching and veto decisions are bitwise identical."
)
