"""Replay the frozen 60 E episodes through the new shared C++ planner/cursor."""

from baseline import verify_archive
from pathlib import Path
import argparse
import atexit
import ctypes as ct
import json
import sys
import time
import numpy as np

sys.path[:0] = [
    str(Path(__file__).resolve().parents[2] / "controller/terminal/jerk_sweep")
]
import experiment as exp
from run import RESULT, read, save
from cohort import ROOT, selected, sha
from planner import transforms
from cr35_env import _orientation_vector
from cr35_runtime.policy_inference import Policy, BASELINE_SHA

CORE = ROOT / "build/cr35_next"


class Core:
    def __init__(self, dll, q):
        self.lib = ct.CDLL(str(dll))
        f64 = np.ctypeslib.ndpointer(dtype=np.float64, flags="C_CONTIGUOUS")
        i32 = np.ctypeslib.ndpointer(dtype=np.int32, flags="C_CONTIGUOUS")
        self.lib.next_create.argtypes = [f64, f64, f64, f64]
        self.lib.next_create.restype = ct.c_void_p
        self.lib.next_destroy.argtypes = [ct.c_void_p]
        self.lib.next_preview.argtypes = [
            ct.c_void_p,
            ct.c_uint64,
            f64,
            f64,
            f64,
            f64,
            f64,
            f64,
            i32,
        ]
        self.lib.next_preview.restype = ct.c_int
        self.lib.next_resolve.argtypes = [
            ct.c_void_p,
            ct.c_uint64,
            ct.c_int,
            f64,
            f64,
            i32,
        ]
        self.lib.next_resolve.restype = ct.c_int
        self.lib.next_tick.argtypes = [ct.c_void_p, f64, f64]
        self.lib.next_tick.restype = ct.c_int
        self.model = transforms()
        self.bounds = np.array([[-2 * np.pi] * 6, [2 * np.pi] * 6], dtype=float)
        self.bounds[:, 2] = [-2.93215314, 2.93215314]
        self.goal = np.r_[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0]
        self.handle = None
        self.qinit = q

    def reset(self, env):
        self.close()
        self.goal = np.r_[env.goal_position, env.goal_orientation].astype(float)
        self.bounds = np.array(
            [env.lower_limits, env.upper_limits], dtype=float, order="C"
        )
        initial = np.r_[env.joints, np.zeros(12)].astype(float)
        self.qinit = env.joints.copy()
        self.current_reference = initial[:18].reshape(3, 6).copy()
        self.handle = self.lib.next_create(self.model, self.bounds, self.goal, initial)
        if not self.handle:
            raise RuntimeError(
                "next_create rejected model, pose, bounds or initial reference"
            )

    def close(self):
        if self.handle:
            self.lib.next_destroy(self.handle)
            self.handle = None

    def preview(self, seq, state, feedback, action):
        self.current_reference = np.asarray(state, dtype=float).copy()
        diag = np.empty(26)
        final = np.empty((1600, 24))
        brake = np.empty((1600, 24))
        info = np.zeros(4, dtype=np.int32)
        rc = self.lib.next_preview(
            self.handle,
            seq,
            np.ascontiguousarray(state.ravel()),
            np.ascontiguousarray(feedback.ravel()),
            np.ascontiguousarray(action, dtype=float),
            diag,
            final,
            brake,
            info,
        )
        if rc:
            raise RuntimeError(f"preview rc={rc}, seq={seq}")
        return dict(
            seq=seq,
            diag=diag,
            final=final[: info[0]].reshape(-1, 4, 6).copy(),
            brake=brake[: info[1]].reshape(-1, 4, 6).copy(),
            continuing=bool(info[2]),
        )

    def resolve(self, seq, veto):
        out = np.empty((100, 24))
        info = np.zeros(4, dtype=np.int32)
        current = np.ascontiguousarray(self.current_reference.reshape(-1))
        rc = self.lib.next_resolve(self.handle, seq, int(veto), current, out, info)
        if rc:
            raise RuntimeError(f"resolve rc={rc}, seq={seq}")
        result = out[: info[0]].reshape(-1, 4, 6).copy()
        self.current_reference = result[-1, :3].copy()
        return dict(
            phase=int(info[1]),
            count=int(info[0]),
            terminal_end=bool(info[2]),
            samples=result,
        )

    def tick(self, feedback):
        out = np.empty(24)
        rc = self.lib.next_tick(
            self.handle, np.ascontiguousarray(feedback.ravel()), out
        )
        if rc:
            raise RuntimeError(f"cursor tick rc={rc}")
        result = out.reshape(4, 6)
        self.current_reference = result[:3].copy()
        return result


def statistics(row, samples):
    a = samples
    peak = np.max(abs(a[:, 1:]), axis=(0, 2))
    rms = np.sqrt(np.mean(a[:, 1:] ** 2, axis=(0, 2)))
    return dict(
        peak_v=float(peak[0]),
        peak_a=float(peak[1]),
        peak_jerk=float(peak[2]),
        rms_a=float(rms[1]),
        rms_jerk=float(rms[2]),
        jerk_sq_integral=float(np.sum(a[:, 3] ** 2) * 0.001),
    )


def run_one(env, policy, core, rec, lag, output, reference):
    scenario = rec["scenario"]
    sid = scenario["scenario_id"]
    env.reset(options={"scenario": scenario})
    if env._is_collision():
        raise RuntimeError("initial contact")
    core.reset(env)
    q0 = env.joints.copy()
    x = np.array([q0, np.zeros(6), np.zeros(6)])
    points = [env.frames()[0]]
    human = []
    observations = []
    logs = []
    samples = []
    tick = 0
    tail = None
    switch = None
    veto = []
    hit = ""
    outcome = "timeout"
    min_gap = env.last_clearance
    previous_action = None

    def advance(block):
        nonlocal x, tick, hit, min_gap
        for n, row in enumerate(block):
            y = core.tick(x)
            np.testing.assert_array_equal(y, row)
            x = y[:3].copy()
            tick += 1
            env._set_robot_configuration(y[0])
            env._set_human_pose(env.human_phase + tick * 0.001, env.human_base_position)
            env._is_collision()
            hit = env.last_hit
            if tick % 10 == 0 or hit or n == len(block) - 1:
                min_gap = min(
                    min_gap,
                    float(env._capsule_features(env._human_keypoints())[0].min()),
                )
            if hit:
                break
        samples.extend(block[: n + 1].copy())
        x = block[n, :3].copy()
        env.joints = x[0].copy()
        env.joint_velocities = x[1].copy()
        points.append(env.frames()[0])

    for decision in range(160):
        if tick % 100:
            raise AssertionError(f"non 10 Hz boundary at {tick}")
        key = env._human_keypoints()
        human.append(key.copy())
        obs, xyz, vel, age = exp.observe(human, lag // 100)
        action = policy(obs)
        observations.append(obs.copy())
        proposal = core.preview(
            decision + 1, x, np.array([env.joints, env.joint_velocities]), action
        )
        diag = proposal["diag"]
        candidate = (
            tail if tail is not None else (proposal["final"] if diag[6] else None)
        )
        reject = (
            exp.terminal_clear(candidate, xyz, vel, age, tail is None)
            if candidate is not None
            else ""
        )
        if reject:
            veto.append([tick, reject])
            tail = None
            block = core.resolve(decision + 1, True)
            assert block["phase"] == 2 and block["count"] == 100
        elif candidate is not None:
            if switch is None:
                switch = tick
            block = core.resolve(decision + 1, False)
            assert block["phase"] == 1
            tail = (
                proposal["final"][block["count"] :]
                if tail is None
                else candidate[block["count"] :]
            )
        else:
            block = core.resolve(decision + 1, False)
            assert block["phase"] == 0 and block["count"] == 100
        stop_end = proposal["brake"][-1, 0]
        logs.append(np.r_[tick, block["phase"], age, action, diag, stop_end])
        advance(block["samples"])
        if hit:
            break
        if block["phase"] == 1 and block["terminal_end"]:
            mm, deg = exp.errors()
            outcome = "success" if mm <= 3 and deg <= 2 else "pose_miss"
            break
        env.previous_action = action.copy()
        env.step_count = decision + 1
    mm, deg = exp.errors()
    spatial = exp.separation(np.asarray(points), exp.ref(env, rec))["spatial"]
    env._set_robot_configuration(x[0])
    if hit:
        outcome = hit
    if outcome == "success" and scenario["must_bypass"] and not spatial:
        outcome = "bypass_failed"
    if outcome == "success" and np.max(abs(x[1:])) >= 1e-7:
        raise AssertionError("moving at terminal")
    a = np.asarray(samples, dtype=float)
    result = dict(
        scenario_id=sid,
        hole=scenario["hole"],
        kind=scenario["kind"],
        must_bypass=scenario["must_bypass"],
        mode="pass_goal",
        delay_ms=lag,
        success=outcome == "success",
        collision=bool(hit),
        contact=hit,
        outcome=outcome,
        samples=len(a),
        elapsed_s=len(a) * 0.001,
        decisions=len(logs),
        switch_ms=switch,
        vetoes=len(veto),
        position_mm=mm,
        orientation_deg=deg,
        final_v=float(abs(x[1]).max()),
        final_a=float(abs(x[2]).max()),
        min_capsule_mm=min_gap * 1000,
        spatial=spatial,
        **statistics({}, a),
    )
    trace = output / f"{sid}.npz"
    np.savez_compressed(
        trace,
        q_v_a_j=a,
        initial_q=q0,
        goal_pose=core.goal,
        decision=np.asarray(logs),
        observations=np.asarray(observations),
        truth_keypoints=np.asarray(human),
        veto_json=json.dumps(veto),
        link_xyz=np.asarray(points),
    )
    result["trace_sha256"] = sha(trace)
    save(output / f"{sid}.json", result)
    return result


def main():
    verify_archive()
    spec = verify_archive()
    assert len(spec["protocol"]["cases"]) == 20 and spec["runtime_jerk"] == 100
    run_root = Path(sys.argv[1]).resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    cases = selected()[0]
    pi = Policy()
    assert pi.sha256 == BASELINE_SHA
    exp.init()
    binaries = list(CORE.glob("01_*/Release/cr35_next.dll"))
    if len(binaries) != 1:
        raise RuntimeError(f"expected this task's single core DLL, found {binaries}")
    core = Core(binaries[0], exp.env.joints.copy())
    try:
        for lag in (0, 100, 200):
            out = run_root / f"{lag}"
            out.mkdir(exist_ok=True)
            for rec in cases:
                row = run_one(exp.env, pi, core, rec, lag, out, None)
                print(
                    lag, row["scenario_id"], row["outcome"], row["samples"], flush=True
                )
    finally:
        core.close()
        exp.env.close()
    print("PASS 60 shared-core E reproductions per delay")


if __name__ == "__main__":
    main()
