"""Draw a new stratified test set independently of rule and policy performance."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone

import numpy as np

from freeze_dynamic import RUN, digest, read, save
from expand_dynamic_splits import mutate, signature, within_region
from timing_env import Timing, find_path

OLD = RUN.parent / "dynamic_timing_v2"
SOURCE = RUN.parent / "dynamic_timing_v3"
V2 = RUN.parent / "dynamic_timing_v2"


def build_half(job):
    hole, block = job
    seed = 781000 + 100*hole + block
    rng = np.random.default_rng(seed)
    sources = [s for s in read(OLD/"train.json") if s["hole"] == hole]
    excluded = []
    for folder in (OLD, SOURCE):
        for split in ("train", "validation", "test"):
            path = folder / (split + ".json")
            if path.exists():
                excluded.extend(read(path))
    known = {signature(row) for row in excluded}
    pool_seen = set()
    sim = Timing()
    dest = RUN/f"pool_{seed}.json"
    accepted = []
    counts = Counter()
    quotas = {True: 18 if block == 0 else 17, False: 7 if block == 0 else 8}
    try:
        for i in range(1000):
            source = sources[int(rng.integers(len(sources)))]
            scenario = mutate({"scenario":source},rng,"test",seed*10000+i)
            scenario["scenario_id"] = seed*10000 + i
            sig = signature(scenario)
            if sig in known or sig in pool_seen:
                continue
            if not within_region(scenario):
                continue
            sim.features.clear()
            sim.reset(scenario)
            if sim.start_collision:
                continue
            outcome = ""
            while not outcome:
                outcome, _ = sim.step(1)
            blocked = outcome != "success"
            if counts[blocked] == quotas[blocked]:
                continue
            sim.reset(scenario)
            plan = find_path(sim)
            if plan is None:
                continue
            for move in plan:
                status, _ = sim.step(move)
                if status:
                    break
            if status != "success":
                raise RuntimeError("Invalid offline trajectory")
            accepted.append(dict(scenario=scenario,id=scenario["scenario_id"],hole=hole,
                                 nominal=outcome,plan=plan,planner_min_m=sim.minimum))
            pool_seen.add(sig)
            counts[blocked] += 1
            save(dest,accepted)
            if len(accepted)%5 == 0:
                print("Pool",seed,i+1,len(accepted),counts,flush=True)
            if counts == quotas:
                return seed
        raise RuntimeError(f"Insufficient independent test cases {counts}")
    finally:
        sim.close()


def main():
    if RUN == OLD or (RUN/"test.json").exists():
        raise RuntimeError("Use a fresh run or preserve the existing frozen test manifest")
    RUN.mkdir(exist_ok=True)
    p = read(RUN/"protocol.json")
    if not (RUN/"train.json").exists() or not (RUN/"validation.json").exists():
        raise RuntimeError("Prepare training and validation manifests first")
    # Initialise only the immutable geometry during candidate generation.
    save(RUN/"building.json",dict(environment_sha256=p["environment_sha256"]))
    with ProcessPoolExecutor(max_workers=4) as pool:
        seeds = list(pool.map(build_half, [(1,0),(1,1),(2,0),(2,1)]))
    plans = [row for seed in seeds for row in read(RUN/f"pool_{seed}.json")]
    test = [row.pop("scenario") for row in plans]
    old = [s for folder in (V2,SOURCE) for split in ("train","validation","test")
           for s in read(folder/f"{split}.json")]
    old += [s for split in ("train","validation") for s in read(RUN/f"{split}.json")]
    known = {signature(s) for s in old}
    profiles = {tuple(s["base_m"]) for s in old}
    for s in test:
        assert signature(s) not in known and tuple(s["base_m"]) not in profiles
        known.add(signature(s))
        profiles.add(tuple(s["base_m"]))
    assert len(test)==100 and sum(r["nominal"]!="success" for r in plans)==70
    save(RUN/"test.json",test)
    save(RUN/"preflight_test.json",plans)
    for split in ("train","validation"):
        (RUN/f"preflight_{split}.json").write_bytes((OLD/f"preflight_{split}.json").read_bytes())
    p["manifests"]["test"]["sha256"] = digest(RUN/"test.json")
    p.update(frozen_at=datetime.now(timezone.utc).isoformat(),
             population="35 nominally blocked and 15 clear per hole. Feasibility by time search. New draws around training families.",
             screening_seeds=dict(test=seeds, train_and_validation=read(SOURCE/"protocol.json")["screening_seeds"]),
             distinct_motion_profiles=len({tuple(s["base_m"]) for s in old[:90]+test}),
             prior_test_excluded=digest(SOURCE/"test.json"))
    save(RUN/"protocol.json",p)
    print("Frozen new dataset",p["manifests"],flush=True)


if __name__=="__main__":
    main()
