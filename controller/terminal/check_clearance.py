"""Independent arm-human distance on every saved millisecond, including the extended runs."""

from cohort import OUT, selected, sha
from cr35_ruckig_env import Task, read
from verify_results import write_csv
import pybullet as pb
from concurrent.futures import ProcessPoolExecutor
import atexit
import numpy as np


def init():
    global env
    env = Task()
    atexit.register(env.close)


def measure(job):
    scenario, path = job
    row = read(path)
    extended = path.parent.parent == OUT / "distance_check"
    env.reset(options={"scenario": scenario})
    file = path.with_suffix(".npz")
    linear = path.parent.name.startswith("linear")
    if not linear and sha(file) != row["trace_sha256"]:
        raise ValueError("trace changed")
    with np.load(file) as data:
        states = data["controller_q_v_a_j" if linear else "q_v_a_j"]
    closest = 0.1
    when = None
    pair = None
    first = None
    client = env.client
    for ms, sample in enumerate(states, 1):
        env._set_robot_configuration(sample[0])
        env._set_human_pose(env.human_phase + ms * 0.001, env.human_base_position)
        pts = pb.getClosestPoints(
            env.robot_id, env.human_id, 0.1, physicsClientId=client
        )
        for pt in pts:
            if pt[8] <= 0 and first is None:
                first = ms
            if pt[8] < closest:
                closest = pt[8]
                pair = (pt[3], pt[4])
                when = ms

    def link(body, index):
        return (
            pb.getJointInfo(body, index, physicsClientId=client)[12]
            if index >= 0
            else pb.getBodyInfo(body, physicsClientId=client)[0]
        ).decode()

    return dict(
        group=path.parent.name,
        scenario_id=scenario["scenario_id"],
        extended=extended,
        ticks=len(states),
        first_zero_ms=first,
        min_gap_mm=closest * 1000 if pair else None,
        min_tick=when,
        body_pair=(
            (link(env.robot_id, pair[0]) + "/" + link(env.human_id, pair[1]))
            if pair
            else ""
        ),
    )


if __name__ == "__main__":
    scenes = {r["scenario"]["scenario_id"]: r["scenario"] for r in selected()[0]}
    files = (
        sorted((OUT / "factorial").glob("*/70*.json"))
        + sorted(OUT.glob("linear*/70*.json"))
        + sorted((OUT / "distance_check").glob("*/70*.json"))
    )
    if len(files) != 320:
        raise ValueError("missing episodes")
    with ProcessPoolExecutor(max_workers=6, initializer=init) as pool:
        rows = []
        for i, r in enumerate(
            pool.map(measure, [(scenes[int(f.stem)], f) for f in files]), 1
        ):
            if i % 20 == 0:
                print(i, flush=True)
            rows.append(r)
    write_csv(OUT / "distance_check" / "clearance.csv", rows)
    print("checked", sum(r["ticks"] for r in rows), "samples")
    print(
        "nonpositive",
        [
            (r["group"], r["scenario_id"], r["extended"])
            for r in rows
            if r["first_zero_ms"] is not None
        ],
    )
