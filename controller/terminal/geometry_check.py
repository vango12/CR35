"""Secondary simulation only. Continue positive-gap human events to distance <= 0."""

from cohort import OUT, selected, sha
import experiment as exp
from planner import MODES
from cr35_ruckig_env import Task, read
import pybullet as p
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from verify_results import write_csv


class DistanceTask(Task):
    def _is_collision(self, include_human=True, full=False):
        if not super()._is_collision(include_human, full):
            return False
        if self.last_hit != "human":
            return True
        # A cached manifold can have positive separation. Preserve all other
        # contact tests and only apply a zero threshold to human-body pairs.
        if p.getClosestPoints(
            self.robot_id, self.human_id, 0.0, physicsClientId=self.client
        ):
            return True
        if super()._is_collision(False, full):
            return True
        if self.tool_hits([self.human_id], full):
            self.last_hit = "tool_human"
            return True
        self.last_hit = ""
        return False


def init():
    exp.Task = DistanceTask
    exp.init()


def replay(pair):
    path, rec = pair
    old = read(path)
    mode = MODES.index(old["mode"])
    root = OUT / "distance_check"
    (root / path.parent.name).mkdir(exist_ok=True, parents=True)
    row = exp.run_case(rec, mode, old["delay_ms"] // 100, root)
    stored = path.with_suffix(".npz")
    if sha(stored) != old["trace_sha256"]:
        raise ValueError("input changed")
    with np.load(stored) as a, np.load(root / path.parent.name / stored.name) as b:
        np.testing.assert_array_equal(a["q_v_a_j"], b["q_v_a_j"][: old["samples"]])
    separation = None
    if row["contact"] == "human":
        env = exp.env
        separation = (
            min(
                pt[8]
                for pt in p.getClosestPoints(
                    env.robot_id, env.human_id, 0.1, physicsClientId=env.client
                )
            )
            * 1000
        )
        assert separation <= 0.0
    return dict(
        group=path.parent.name,
        scenario_id=old["scenario_id"],
        original_tick=old["samples"],
        revised_outcome=row["outcome"],
        revised_tick=row["samples"],
        extra_ms=row["samples"] - old["samples"],
        gap_mm=separation,
        identical_prefix=True,
    )


if __name__ == "__main__":
    cases = {c["scenario"]["scenario_id"]: c for c in selected()[0]}
    files = sorted((OUT / "factorial").glob("*/70*.json"))
    if len(files) != 240:
        raise ValueError("not complete")
    jobs = [(f, cases[int(f.stem)]) for f in files if read(f)["contact"] == "human"]
    with ProcessPoolExecutor(max_workers=5, initializer=init) as pool:
        rows = list(pool.map(replay, jobs))
    write_csv(OUT / "distance_check" / "continued.csv", rows)
    for row in rows:
        print(row, flush=True)
