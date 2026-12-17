"""Before training, search and replay an independent time-expanded path for every scene."""
import sys
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from timing_env import RUN, Timing, find_path, rule, load_split
from freeze_dynamic import save


def preflight(split):
    sim = Timing()
    report = []
    features = []
    actions = []
    try:
        for i, scene in enumerate(load_split(split)):
            sim.reset(scene)
            if sim.start_collision:
                raise RuntimeError("Initial contact " + str(scene["scenario_id"]))
            row = {"id": scene["scenario_id"], "hole": scene["hole"]}
            while True:
                event, _ = sim.step(1)
                if event:
                    break
            row.update(nominal=event, nominal_steps=sim.t)
            sim.reset(scene)
            # DFS tests the earliest next edge and backtracks through time if needed.
            path = find_path(sim)
            if path is not None:
                for gate in path:
                    event, _ = sim.step(gate)
                    if event:
                        break
                if event != "success":
                    raise RuntimeError(f"Independent plan replay failed {row}")
            row["plan"] = path
            row["planner_min_m"] = sim.minimum if path is not None else None
            sim.reset(scene)
            while True:
                obs = sim.observation()
                gate = path[sim.t] if sim.horizon and path else rule(sim.look())
                if split == "train":
                    features.append(obs)
                    actions.append(gate)
                event, _ = sim.step(gate)
                if event:
                    break
            row.update(teacher_status=event, teacher_sequence=sim.steps)
            report.append(row)
            if (i+1) % 5 == 0 or path is None:
                save(RUN / ("preflight_" + split + ".json"), report)
                print(split, len(report), Counter(x["nominal"] for x in report),
                      "planned", sum(x["plan"] is not None for x in report),
                      "teacher", Counter(x["teacher_status"] for x in report), flush=True)
            sim.features.clear()
        if split == "train":
            np.savez_compressed(RUN / "teacher.npz", obs=np.asarray(features), gate=np.asarray(actions))
        return all(x["plan"] is not None for x in report)
    finally:
        sim.close()


if __name__ == "__main__":
    started = time.time()
    splits = sys.argv[1:] or ["train", "validation", "test"]
    with ProcessPoolExecutor(max_workers=3) as pool:
        checks = list(pool.map(preflight, splits))
    if not all(checks):
        raise RuntimeError("Some reference paths are infeasible")
    print("verified", splits, time.time() - started, flush=True)
