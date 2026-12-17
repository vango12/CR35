"""Check new-core closed-loop replay against frozen E for all 60 episode inputs."""

from baseline import verify_archive
from run import RESULT
from pathlib import Path
import csv, json, hashlib, numpy as np, sys

old = RESULT / "E"
new = Path(sys.argv[1])
spec = verify_archive()
assert len(spec["protocol"]["cases"]) == 20
rows = []
fields = [
    "outcome",
    "success",
    "collision",
    "contact",
    "samples",
    "decisions",
    "switch_ms",
    "vetoes",
    "position_mm",
    "orientation_deg",
    "final_v",
    "final_a",
    "min_capsule_mm",
    "spatial",
]
for delay in (0, 100, 200):
    for episode in sorted((old / f"pass_goal_{delay}").glob("*.json")):
        sid = episode.stem
        a = json.loads(episode.read_text())
        bfile = new / str(delay) / f"{sid}.npz"
        b = json.loads(bfile.with_suffix(".json").read_text())
        for key in fields:
            if a[key] != b[key]:
                raise AssertionError(
                    f"{delay} {sid} metadata {key}: {a[key]} != {b[key]}"
                )
        with np.load(episode.with_suffix(".npz")) as x, np.load(bfile) as y:
            for key in (
                "q_v_a_j",
                "decision",
                "observations",
                "truth_keypoints",
                "link_xyz",
                "goal_pose",
            ):
                if not np.array_equal(x[key], y[key]):
                    xval = x[key].astype(float)
                    yval = y[key].astype(float)
                    if xval.shape != yval.shape:
                        raise AssertionError(
                            f"{delay} {sid} {key} shape {xval.shape} != {yval.shape}"
                        )
                    raise AssertionError(
                        f"{delay} {sid} {key} maxdiff={abs(xval-yval).max()}"
                    )
        rows.append(
            dict(
                delay_ms=delay,
                scenario_id=sid,
                outcome=b["outcome"],
                samples=b["samples"],
                q_dq_ddq_jerk_bitwise_equal=True,
                actions_bitwise_equal=True,
                observations_bitwise_equal=True,
                events_bitwise_equal=True,
            )
        )
with (new / "closed_loop_comparison.csv").open(
    "w", encoding="utf-8-sig", newline=""
) as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys())
    w.writeheader()
    w.writerows(rows)
print(
    "PASS",
    len(rows),
    "episodes",
    sum(r["samples"] for r in rows),
    "samples; metadata and six channel tensors bitwise equal",
)
