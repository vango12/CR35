"""One-shot paired evaluation. Only the selected policy is run on the frozen test split."""
import csv
import json
import os
from collections import Counter

from DSAC_train import _load_torch
from freeze_dynamic import RUN, digest, read, save
from timing_env import Timing, load_split
from dynamic_train import assert_finite, contract_for, evaluate_one, make_model, summarize


def export_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    selection = read(RUN / "selection.json")
    selected = selection["selected"]
    if selection["protocol"] != digest(RUN/"protocol.json") or selection["sha256"] != digest(RUN/"selected.pt"):
        raise RuntimeError("Changed protocol or model")
    cases = load_split("test")
    assert len(cases) >= 100 and len({s["scenario_id"] for s in cases}) == len(cases)
    assert Counter(s["hole"] for s in cases) == {1: len(cases)//2, 2: len(cases)//2}
    torch = _load_torch()
    torch.set_num_threads(1)
    sim = Timing()
    contract = read(RUN/"policy_contract.json")
    expected = json.loads(json.dumps(contract_for(sim,selected["seed"])))
    assert contract == expected
    model = make_model(torch,contract)
    model.networks.load_state_dict(torch.load(RUN/"selected.pt",weights_only=True,map_location="cpu"),strict=True)
    model.networks.eval()
    assert_finite(torch,model.networks)
    print("Reloaded in process",os.getpid(),selection["sha256"],flush=True)
    modes = ["zero","wait","dsac"]
    results = {mode: [] for mode in modes}
    comparisons = []
    ledger = RUN/"test_episodes.jsonl"
    if ledger.exists():
        raise RuntimeError("Formal test ledger already exists")
    try:
        with ledger.open("x",encoding="utf-8") as stream:
            for index,scene in enumerate(cases):
                trio = {name:evaluate_one(sim,scene,name,model.networks,torch) for name in modes}
                blocked = bool(trio["zero"]["timeout"] or trio["zero"]["collision"])
                comparison = dict(scenario_id=scene["scenario_id"],hole=scene["hole"],blocked=blocked)
                for mode,row in trio.items():
                    row["blocked"] = blocked
                    results[mode].append(row)
                    stream.write(json.dumps(row,allow_nan=False)+"\n")
                    for key,value in row.items():
                        if key not in ("trace","hole","scenario_id","blocked","mode"):
                            comparison[mode+"_"+key] = value
                stream.flush()
                comparison["rescued_vs_zero"] = blocked and trio["dsac"]["success"]
                comparison["dsac_minus_rule"] = int(trio["dsac"]["success"]) - int(trio["wait"]["success"])
                comparisons.append(comparison)
                sim.features.clear()
                if (index+1)%10 == 0:
                    print("Test",index+1,{m:sum(x["success"] for x in results[m]) for m in modes},flush=True)
    finally:
        sim.close()
    export_csv(RUN/"comparison.csv",comparisons)
    export_csv(RUN/"episodes.csv",[{k:v for k,v in row.items() if k!="trace"}
                                   for m in modes for row in results[m]])
    stats = {}
    for mode, rows in results.items():
        subsets = {"overall":rows, "blocked":[x for x in rows if x["blocked"]]}
        for h in (1,2):
            subsets[f"hole{h}"] = [x for x in rows if x["hole"]==h]
            subsets[f"hole{h}_blocked"] = [x for x in subsets[f"hole{h}"] if x["blocked"]]
        stats[mode] = {k:summarize(v) if v else None for k,v in subsets.items()}
    dsac = stats["dsac"]
    criteria = dict(converged=selected["converged"], balanced=len(cases)>=100,
                    blocked_minimum=dsac["blocked"]["n"]>=50,
                    overall=dsac["overall"]["rate"]>=.95, blocked=dsac["blocked"]["rate"]>=.95,
                    collision_free=dsac["overall"]["collisions"]==0)
    paired = dict(rescued=sum(x["rescued_vs_zero"] for x in comparisons),
                  wins_vs_wait=sum(x["dsac_minus_rule"]==1 for x in comparisons),
                  losses_vs_wait=sum(x["dsac_minus_rule"]==-1 for x in comparisons),
                  blocked_hold_resume=sum(x["blocked"] and x["dsac_resume_count"]>0 for x in comparisons),
                  blocked_reversed=sum(x["blocked"] and x["dsac_reversals"]>0 for x in comparisons),
                  identical_rule_actions=sum([z[3] for z in a["trace"]]==[z[3] for z in b["trace"]]
                                             for a,b in zip(results["wait"],results["dsac"])))
    save(RUN/"acceptance.json",dict(pid=os.getpid(),selection=selection,stats=stats,criteria=criteria,
                                    paired=paired,passed=all(criteria.values()),
                                    ledger_sha256=digest(ledger)))
    print("Acceptance",criteria,paired,flush=True)


if __name__ == "__main__":
    main()
