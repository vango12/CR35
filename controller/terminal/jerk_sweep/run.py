"""Frozen 20-scene jerk sweep. Uses the original experiment loop without changing it."""

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
T = HERE.parent
sys.path.insert(0, str(T))
from cohort import ROOT, DSAC, OUT, manifest, selected, sha
import experiment as exp
from planner import Planner, URDF
from cr35_ruckig_env import verify, read, save
from cr35_runtime.policy_inference import Policy
import numpy as np
import ctypes as ct
import atexit
import time
import argparse
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

RESULT = DSAC / "runs/jerk_sweep20"
LIMITS = dict(zip("ABCDEF", [10, 20, 30, 50, 100, "inf"]))
DELAYS = (0, 100, 200)
BIN = ROOT / "build/jerk_sweep20/Release"


def dll(g):
    return BIN / f"jerk_{g}.dll"


def folder(root, g, delay):
    return root / g / f"pass_goal_{delay}"


def get_planner(g):
    planner = Planner(dll(g))
    planner.lib.jerk_limit.restype = ct.c_double
    if planner.lib.jerk_limit() != float(LIMITS[g]):
        raise ValueError("unexpected jerk limit")
    return planner


def protocol():
    verify()
    spec = manifest()
    if read(OUT / "cohort.json") != spec:
        raise ValueError("original cohort changed")
    previous = read(OUT / "factorial/protocol.json")
    old = previous.pop("sources")
    assert previous == spec
    sources = [
        T / f
        for f in ("experiment.py", "cohort.py", "planner.py", "terminal_controller.cpp")
    ] + [ROOT / "cr35_runtime/policy_inference.py", DSAC / "cr35_env.py", URDF]
    if any(sha(p) != old[p.name] for p in sources):
        raise ValueError("original source changed")
    for r in spec["cases"]:
        assert read(OUT / "linear" / f"{r['scenario_id']}.json")["success"]
    sources.extend(
        [
            HERE / "CMakeLists.txt",
            HERE / "run.py",
            T.parent / "src/dsac_action_adapter.cpp",
            T.parent / "src/safety_supervisor.cpp",
            DSAC / "cr35_ruckig_env.py",
        ]
    )
    spec.update(
        limits=[1, 2],
        jerk_rad_s3=LIMITS,
        beta=0.5,
        terminal=True,
        sources={str(p.relative_to(ROOT)): sha(p) for p in sources},
        binaries={g: sha(dll(g)) for g in LIMITS},
    )
    return spec


def init():
    global engines
    cfg = exp.default_cfg()
    cfg["sim_hz"] = 1000
    exp.env = exp.Task(767, cfg)
    atexit.register(exp.env.close)
    exp.policy = Policy()
    engines = {g: get_planner(g) for g in LIMITS}


def baseline_match(file):
    original = OUT / "factorial" / file.parent.name / file.name
    with np.load(original) as a, np.load(file) as b:
        for field in (
            "q_v_a_j",
            "observations",
            "decision",
            "truth_keypoints",
            "goal_pose",
        ):
            np.testing.assert_array_equal(a[field], b[field])
    p = read(original.with_suffix(".json"))
    q = read(file.with_suffix(".json"))
    assert all(p[k] == q[k] for k in ("outcome", "samples", "switch_ms", "vetoes"))


def one(job):
    rec, g, lag, root = job
    exp.planner = engines[g]
    row = exp.run_case(rec, 3, lag // 100, root / g)
    if g == "A":
        baseline_match(folder(root, g, lag) / f"{row['scenario_id']}.npz")
    return row["outcome"], row["samples"]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=7)
    p.add_argument("--out", type=Path, default=RESULT)
    args = p.parse_args()
    root = args.out.resolve()
    spec = protocol()
    path = root / "protocol.json"
    if path.exists() and read(path) != spec:
        raise ValueError("choose a fresh --out for changed build")
    save(path, spec)
    cases = selected()[0]
    jobs = []
    for lag in DELAYS:
        for rec in cases:
            for g in LIMITS:
                dest = folder(root, g, lag)
                dest.mkdir(parents=True, exist_ok=True)
                f = dest / f"{rec['scenario']['scenario_id']}.json"
                if (
                    f.exists()
                    and f.with_suffix(".npz").exists()
                    and sha(f.with_suffix(".npz")) == read(f)["trace_sha256"]
                ):
                    if g == "A":
                        baseline_match(f.with_suffix(".npz"))
                    continue
                jobs.append((rec, g, lag, root))
    started = time.monotonic()
    errors = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init) as pool:
        work = {pool.submit(one, job): job for job in jobs}
        for i, f in enumerate(as_completed(work), 1):
            rec, g, lag, _ = work[f]
            sid = rec["scenario"]["scenario_id"]
            try:
                label, n = f.result()
            except Exception:
                errors.append([g, lag, sid, traceback.format_exc()])
                label, n = "ERROR", 0
                print(errors[-1], flush=True)
            print(
                i,
                len(jobs),
                g,
                lag,
                sid,
                label,
                n,
                round(time.monotonic() - started, 1),
                flush=True,
            )
    save(root / "errors.json", errors)
    if errors:
        raise RuntimeError(f"{len(errors)} cases need investigation")
    print("PASS 360 cases including 60 baseline matches")


if __name__ == "__main__":
    main()
