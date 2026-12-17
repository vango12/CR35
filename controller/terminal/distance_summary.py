"""Reconcile original stop events against the nonpositive distance replay."""

from cohort import OUT
from verify_results import write_csv
from collections import Counter
from statistics import mean
import csv
import json


def read_csv(path):
    with path.open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


if __name__ == "__main__":
    dist = OUT / "distance_check"
    main = OUT / "factorial"
    original = read_csv(main / "episodes.csv")
    extra = read_csv(dist / "continued.csv")
    distances = read_csv(dist / "clearance.csv")
    assert len(original) == 300 and len(extra) == 20 and len(distances) == 320
    assert sum(int(r["ticks"]) for r in distances if r["extended"] == "False") == sum(
        int(r["samples"]) for r in original
    )
    assert not any(r["first_zero_ms"] for r in distances if r["extended"] == "False")
    d = {
        (r["group"], r["scenario_id"]): r for r in distances if r["extended"] == "True"
    }
    events = {(r["group"], r["scenario_id"]): r for r in extra}
    assert d.keys() == events.keys()
    output = []
    for r in original:
        if r["mode"] == "linear":
            continue
        group = r["mode"] + "_" + r["delay_ms"]
        key = (group, r["scenario_id"])
        outcome = r["outcome"]
        elapsed = float(r["elapsed_s"])
        if outcome == "human":
            e = events[key]
            assert (
                int(e["original_tick"]) == int(r["samples"])
                and e["identical_prefix"] == "True"
            )
            outcome = e["revised_outcome"]
            elapsed = int(e["revised_tick"]) / 1000.0
            assert (outcome == "human") == bool(d[key]["first_zero_ms"])
            if outcome == "human":
                assert d[key]["first_zero_ms"] == e["revised_tick"]
            if outcome == "success":
                end = json.loads(
                    (dist / group / (r["scenario_id"] + ".json")).read_text()
                )
                assert (
                    end["success"]
                    and end["position_mm"] <= 3.0
                    and end["orientation_deg"] <= 2.0
                )
                assert max(end["final_v"], end["final_a"]) < 1.0e-7
        else:
            assert key not in events
        output.append(
            dict(
                group=group,
                scenario_id=r["scenario_id"],
                primary=r["outcome"],
                outcome=outcome,
                elapsed_s=elapsed,
            )
        )
    write_csv(dist / "episodes.csv", output)
    summary = []
    for g in sorted({r["group"] for r in output}):
        rows = [r for r in output if r["group"] == g]
        assert len(rows) == 20
        hits = Counter(r["outcome"] for r in rows)
        assert set(hits) <= set(["success", "human", "timeout"])
        summary.append(
            dict(
                group=g,
                successes=hits["success"],
                contacts=hits["human"],
                timeouts=hits["timeout"],
                success_pct=hits["success"] * 5,
                contact_pct=hits["human"] * 5,
                mean_s=mean(r["elapsed_s"] for r in rows if r["outcome"] == "success"),
            )
        )
    write_csv(dist / "summary.csv", summary)
    print(
        "PASS",
        len(original),
        len(extra),
        sum(int(r["ticks"]) for r in distances),
        "ticks",
    )
