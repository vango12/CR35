"""Keep original scores. Recheck positive-gap arm/human events and measure every path."""

from run import (
    RESULT,
    LIMITS,
    DELAYS,
    folder,
    selected,
    protocol,
    exp,
    get_planner,
    read,
    sha,
)
import argparse
from concurrent.futures import ProcessPoolExecutor
import numpy as np
from geometry_check import DistanceTask
from contact_audit import audit
import check_clearance as clearance
from verify_results import write_csv
import atexit


def init():
    global engines, sim
    exp.Task = DistanceTask
    exp.init()
    engines = {g: get_planner(g) for g in LIMITS}
    sim = clearance.Task()
    clearance.env = sim
    atexit.register(sim.close)


def replay(job):
    root, g, lag, rec = job
    sid = rec["scenario"]["scenario_id"]
    path = folder(root, g, lag) / f"{sid}.json"
    row = read(path)
    key = dict(group=g, delay_ms=lag, scenario_id=sid)
    event = {}
    if row["collision"]:
        event = audit(sim, rec["scenario"], path.with_suffix(".npz"), row)
        event.pop("group")

    def distance(p):
        data = clearance.measure((rec["scenario"], p))
        data.pop("group")
        data.pop("extended")
        return data

    base = distance(path)
    secondary = row
    extended = base
    if row["contact"] == "human":
        exp.planner = engines[g]
        dest = root / "distance" / g
        destpath = dest / path.parent.name / path.name
        destpath.parent.mkdir(exist_ok=True, parents=True)
        secondary = exp.run_case(rec, 3, lag // 100, dest)
        with np.load(path.with_suffix(".npz")) as a, np.load(
            destpath.with_suffix(".npz")
        ) as b:
            np.testing.assert_array_equal(a["q_v_a_j"], b["q_v_a_j"][: row["samples"]])
        extended = distance(destpath)
    if secondary["contact"] == "human":
        assert extended["first_zero_ms"] == secondary["samples"]
    elif extended["first_zero_ms"] is not None:
        raise ValueError("missed contact")
    info = dict(
        **key,
        primary=row["outcome"],
        secondary=secondary["outcome"],
        primary_ms=row["samples"],
        secondary_ms=secondary["samples"],
        first_zero_ms=extended["first_zero_ms"],
        primary_min_arm_gap_mm=base["min_gap_mm"],
        secondary_min_arm_gap_mm=extended["min_gap_mm"],
        arm_pair=extended["body_pair"],
        secondary_min_tick=extended["min_tick"],
    )
    return info, {**event, **key} if event else None


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=type(RESULT), default=RESULT)
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    root = args.out.resolve()
    assert read(root / "protocol.json") == protocol()
    jobs = [(root, g, lag, r) for g in LIMITS for lag in DELAYS for r in selected()[0]]
    assert len(jobs) == 360 and not read(root / "errors.json")
    rows = []
    events = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init) as pool:
        for info, contact in pool.map(replay, jobs):
            rows.append(info)
            if contact:
                events.append(contact)
            if len(rows) % 20 == 0:
                print(len(rows), len(events), flush=True)
    write_csv(root / "distance.csv", rows)
    write_csv(root / "contacts.csv", events)
    print(
        "PASS",
        len(rows),
        "primary",
        len(events),
        "events",
        sum(r["secondary"] in ("human", "tool_human") for r in rows),
        "geometric",
    )
