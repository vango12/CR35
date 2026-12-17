"""Frozen actor, 2 x 2 controller comparison, three human observation delays."""

from cohort import selected, OUT, ROOT, DSAC, sha, manifest
from planner import Planner, MODES, DLL, URDF, DT
import argparse
import atexit
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
import time
import numpy as np
from cr35_ruckig_env import Task, default_cfg, ref, separation, verify, save, read
from cr35_runtime.policy_inference import Policy
from cr35_env import _orientation_vector


def init():
    global env, policy, planner
    cfg = default_cfg()
    cfg["sim_hz"] = 1000
    env = Task(767, cfg)
    atexit.register(env.close)
    policy = Policy()
    planner = Planner()


def observe(frames, delay):
    # The first frame is available at reset. Repeat it until delayed frames arrive.
    i = max(0, len(frames) - 1 - delay)
    xyz = frames[i]
    dv = (xyz - frames[max(0, i - 1)]) * 10.0
    features = env._capsule_features(xyz)
    obs = env._build_true_observation(features)
    obs[18:39] = np.clip(xyz.ravel() / 2.5, -1, 1)
    obs[39:60] = np.clip(dv.ravel() / 2.5, -1, 1)
    return obs, xyz, dv, (len(frames) - 1 - i) * 0.1


def terminal_clear(path, xyz, velocity, age, check_static):
    # Predict using only the seven observed keypoints. The moving human URDF
    # is excluded from preflight. Actual human contacts are scored separately.
    try:
        for i in range(len(path)):
            check_person = (i + 1) % 10 == 0 or i == len(path) - 1
            if not check_static and not check_person:
                continue
            env._set_robot_configuration(path[i, 0])
            if check_static and env._is_collision(include_human=False):
                return "static"
            if check_person:
                predicted = xyz + velocity * (age + (i + 1) * DT)
                if env._capsule_features(predicted)[0].min() <= 0.0:
                    return "person"
        return ""
    finally:
        env._set_robot_configuration(env.joints)
        env.last_hit = ""


def errors():
    pos, ori = env._robot_pose()
    return (
        float(np.linalg.norm(pos - env.goal_position) * 1000.0),
        float(
            np.rad2deg(np.linalg.norm(_orientation_vector(ori, env.goal_orientation)))
        ),
    )


def reached():
    mm, deg = errors()
    return mm <= 3.0 and deg <= 2.0


def run_case(record, mode, delay, out):
    s = record["scenario"]
    sid = s["scenario_id"]
    folder = out / (MODES[mode] + f"_{delay*100}")
    obs0, _ = env.reset(options={"scenario": s})
    if env._is_collision():
        raise ValueError("initial contact")
    planner.reset(env)
    np.testing.assert_allclose(planner.goal, s["target_pose"], atol=2e-6, rtol=0)
    x = np.array([env.joints, np.zeros(6), np.zeros(6)])
    points = [env.frames()[0]]
    frames = []
    measured = []
    blocks = []
    logs = []
    tick = 0
    switch = None
    veto = []
    tail = None
    hit = ""
    result = "timeout"
    min_gap = env.last_clearance

    def advance(block):
        nonlocal tick, x, hit, min_gap
        for i, b in enumerate(block):
            tick += 1
            env._set_robot_configuration(b[0])
            env._set_human_pose(env.human_phase + tick * DT, env.human_base_position)
            env._is_collision()
            hit = env.last_hit
            if tick % 10 == 0 or hit or i == len(block) - 1:
                min_gap = min(
                    min_gap,
                    float(env._capsule_features(env._human_keypoints())[0].min()),
                )
            if hit:
                break
        blocks.append(block[: i + 1].copy())
        x = b[:3].copy()
        env.joints = x[0].copy()
        env.joint_velocities = x[1].copy()
        points.append(env.frames()[0])

    for k in range(160):
        if tick != k * 100:
            raise RuntimeError("unexpected decision time")
        frames.append(env._human_keypoints())
        obs, xyz, vel, age = observe(frames, delay)
        if k == 0:
            np.testing.assert_array_equal(obs, obs0)
        measured.append(obs)
        action = policy(obs)
        track, stop, final, d = planner.plan(x, action, mode)
        if k == 0:
            np.testing.assert_allclose(
                d[:2],
                [np.linalg.norm(obs[12:15]) * 2.5, np.linalg.norm(obs[15:18]) * np.pi],
                atol=2.0e-6,
            )
        active = tail is not None
        proposal = tail if active else (final if d[6] else None)
        reject = (
            terminal_clear(proposal, xyz, vel, age, not active)
            if proposal is not None
            else ""
        )
        if reject:
            veto.append([tick, reject])
            # Stop and re-evaluate at the next 10 Hz boundary. Do not keep executing a vetoed path.
            tail = None
            _, br, _, _ = planner.plan(x, np.zeros(6), 4)
            block = br[:100]
            if len(block) < 100:
                pad = np.zeros((100 - len(block), 4, 6))
                pad[:, 0] = block[-1, 0]
                block = np.concatenate([block, pad])
            phase = 2
        elif proposal is not None:
            if switch is None:
                switch = tick
            block = proposal[:100]
            tail = proposal[100:]
            phase = 1
        else:
            block = track
            phase = 0
        logs.append(np.r_[tick, phase, age, action, d, stop[-1, 0]])
        advance(block)
        if hit:
            break
        if phase == 1 and len(tail) == 0:
            result = "success" if reached() else "pose_miss"
            break
        if mode < 2 and reached():
            # The braking samples are exactly the precomputed tail for this prefix.
            advance(stop)
            result = "success" if reached() else "brake_miss"
            break
        env.previous_action = action.copy()
        env.step_count = k + 1
    mm, deg = errors()
    # ref() sets simulation joints. Capture actual final errors before grading.
    spatial = separation(np.asarray(points), ref(env, record))["spatial"]
    env._set_robot_configuration(x[0])
    if hit:
        result = hit
    if result == "success" and s["must_bypass"] and not spatial:
        result = "bypass_failed"
    if result == "success" and np.max(abs(x[1:])) >= 1.0e-7:
        raise ValueError("terminal state moving")
    samples = np.concatenate(blocks)
    assert len(samples) == tick and np.isfinite(samples).all()
    peak = np.max(abs(samples[:, 1:]), axis=(0, 2))
    rms = np.sqrt(np.mean(samples[:, 1:] ** 2, axis=(0, 2)))
    row = dict(
        scenario_id=sid,
        hole=s["hole"],
        kind=s["kind"],
        must_bypass=s["must_bypass"],
        mode=MODES[mode],
        delay_ms=delay * 100,
        outcome=result,
        success=result == "success",
        collision=bool(hit),
        contact=hit,
        samples=tick,
        elapsed_s=tick * DT,
        decisions=len(logs),
        switch_ms=switch,
        vetoes=len(veto),
        position_mm=mm,
        orientation_deg=deg,
        final_v=float(abs(x[1]).max()),
        final_a=float(abs(x[2]).max()),
        min_capsule_mm=min_gap * 1000,
        spatial=spatial,
        peak_v=peak[0],
        peak_a=peak[1],
        peak_jerk=peak[2],
        rms_a=rms[1],
        rms_jerk=rms[2],
    )
    trace = folder / f"{sid}.npz"
    np.savez_compressed(
        trace,
        q_v_a_j=samples,
        initial_q=env.initial_joints,
        goal_pose=planner.goal,
        decision=np.array(logs),
        observations=np.array(measured),
        truth_keypoints=np.array(frames),
        veto_json=json.dumps(veto),
        link_xyz=np.array(points),
    )
    row["trace_sha256"] = sha(trace)
    save(folder / f"{sid}.json", row)
    return row


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--out", type=Path, default=OUT / "factorial")
    args = parser.parse_args()
    verify()
    cases, _ = selected()
    spec = manifest()
    if read(OUT / "cohort.json") != spec:
        raise ValueError("changed cohort")
    for c in cases:
        sid = c["scenario"]["scenario_id"]
        if not read(OUT / "linear" / f"{sid}.json")["success"]:
            raise ValueError("baseline replay")
    spec["sources"] = {
        p.name: sha(p)
        for p in [
            Path(__file__),
            Path(__file__).with_name("cohort.py"),
            Path(__file__).with_name("planner.py"),
            Path(__file__).with_name("terminal_controller.cpp"),
            ROOT / "cr35_runtime/policy_inference.py",
            DSAC / "cr35_env.py",
            DLL,
            URDF,
        ]
    }
    root = args.out.resolve()
    root.mkdir(exist_ok=True, parents=True)
    path = root / "protocol.json"
    if path.exists() and read(path) != spec:
        raise ValueError("new output directory required")
    save(path, spec)
    jobs = []
    for delay in range(3):
        for mode in range(4):
            folder = root / (MODES[mode] + f"_{delay*100}")
            folder.mkdir(exist_ok=True)
            for c in cases:
                sid = c["scenario"]["scenario_id"]
                row = folder / f"{sid}.json"
                if not row.exists() or not row.with_suffix(".npz").exists() or read(row)["trace_sha256"] != sha(
                    row.with_suffix(".npz")
                ):
                    jobs.append((c, mode, delay, root))
    start = time.monotonic()
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init) as pool:
        futures = [pool.submit(run_case, *job) for job in jobs]
        for i, f in enumerate(as_completed(futures), 1):
            row = f.result()
            print(
                i,
                len(jobs),
                row["mode"],
                row["delay_ms"],
                row["scenario_id"],
                row["outcome"],
                row["elapsed_s"],
                round(time.monotonic() - start, 1),
                flush=True,
            )


if __name__ == "__main__":
    main()
