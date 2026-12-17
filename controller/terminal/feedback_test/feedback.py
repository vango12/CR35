"""Windows simulation only. Independent geometry replay supplies CPU load, never approval."""

from pathlib import Path
import sys, time, uuid, subprocess, csv, json

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "jerk_sweep"))
from run import ROOT, RESULT, selected, get_planner, exp, Policy
from cr35_runtime.shared_memory import Channels, load_library
from verify_results import write_csv
import numpy as np
from multiprocessing import get_context

BIN = ROOT / "build/feedback_test/Release"
OUTPUT = RESULT / "E" / "feedback"
SID = 701000000


def geometry(start, ready):
    lib = load_library(BIN / "feedback_ipc.dll")
    env = exp.Task()
    exp.env = env
    try:
        env.reset(options={"scenario": selected()[0][0]["scenario"]})
        plan = get_planner("E")
        plan.reset(env)
        with np.load(RESULT / "E/pass_goal_0" / f"{SID}.npz") as z:
            y, log, xyz = z["q_v_a_j"], z["decision"], z["truth_keypoints"]
        i = int(np.argmax(log[:, 1] == 1))
        x = y[100 * i - 1, :3]
        env.joints = x[0].copy()
        final = plan.plan(x, log[i, 3:9], 3)[2]
        np.testing.assert_array_equal(final, y[i * 100 :])
        ready.set()
        if not start.wait(60):
            raise TimeoutError("start")
        jobs = []
        for _ in range(12):
            before = lib.cr35_now_ns()
            reason = exp.terminal_clear(
                final, xyz[i], 10 * (xyz[i] - xyz[i - 1]), 0.0, True
            )
            after = lib.cr35_now_ns()
            assert reason == ""
            jobs.append(
                dict(
                    start_ns=before,
                    end_ns=after,
                    duration_ms=(after - before) / 1e6,
                    points=len(final),
                )
            )
        write_csv(OUTPUT / "geometry.csv", jobs)
    finally:
        env.close()


def latest(bridge):
    end = bridge.now_ns() + 10_000_000
    while bridge.now_ns() < end:
        s = bridge.read(max_age_ms=10.0)
        if s is not None:
            return s
    raise TimeoutError("feedback missing")


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    ctx = get_context("spawn")
    start = ctx.Event()
    ready = ctx.Event()
    worker = ctx.Process(target=geometry, args=(start, ready))
    worker.start()
    env = exp.Task()
    proc = None
    try:
        pi = Policy()
        s = selected()[0][0]["scenario"]
        assert s["scenario_id"] == SID
        obs, _ = env.reset(options={"scenario": s})
        for _ in range(10):
            pi(obs)
        if not ready.wait(60):
            raise TimeoutError("geometry init")
        token = "servo_test_" + uuid.uuid4().hex
        proc = subprocess.Popen(
            [
                str(BIN / "servo_mock.exe"),
                token,
                str(OUTPUT / "ticks.csv"),
                *map(str, env.joints),
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        if proc.stdout.readline().strip() != "READY":
            raise RuntimeError(proc.stderr.read())
        rows = []
        with Channels(token, dll=BIN / "feedback_ipc.dll") as bridge:
            origin = bridge.now_ns() + 30_000_000
            for k in range(40):
                deadline = origin + 100_000_000 * k
                while bridge.now_ns() < deadline:
                    time.sleep(0.0004)
                if k == 4:
                    start.set()
                state = latest(bridge)
                now = bridge.now_ns()
                if state.action_sequence != k or state.phase != int(k > 0):
                    raise RuntimeError("missing ack or unexpected phase")
                env.joints = np.array(state.position)
                env.joint_velocities = np.array(state.velocity)
                env._set_robot_configuration(env.joints)
                env.step_count = k
                env._set_human_pose(
                    env.human_phase + (now - origin) / 1e9, env.human_base_position
                )
                points = env._human_keypoints()
                env.human_keypoint_velocity = (
                    (points - prev) * 1e9 / (now - last) if k else np.zeros_like(points)
                )
                prev, last = points, now
                bridge.human(
                    k + 1, now, points.ravel(), env.human_keypoint_velocity.ravel()
                )
                ob = env._build_true_observation()
                if env._is_collision():
                    raise RuntimeError("contact at observation")
                u = pi(ob)
                issued = bridge.now_ns()
                bridge.action(k + 1, u, issued)
                env.previous_action = u
                rows.append(
                    dict(
                        action=k + 1,
                        feedback_sequence=state.sequence,
                        prior_action=state.action_sequence,
                        feedback_ns=state.time_ns,
                        read_ns=now,
                        issued_ns=issued,
                        age_read_ms=(now - state.time_ns) / 1e6,
                        age_issue_ms=(issued - state.time_ns) / 1e6,
                        **{f"q{j+1}": v for j, v in enumerate(state.position)},
                        **{f"u{j+1}": v for j, v in enumerate(u)},
                    )
                )
            _, err = proc.communicate(timeout=4)
            if proc.returncode:
                raise RuntimeError(err)
        worker.join(15)
        if worker.exitcode != 0:
            raise RuntimeError("geometry failure")
        write_csv(OUTPUT / "actions.csv", rows)

        def read_csv(name):
            with (OUTPUT / name).open(encoding="utf-8-sig") as f:
                return list(csv.DictReader(f))

        ticks = read_csv("ticks.csv")
        checks = read_csv("geometry.csv")
        select = [t for t in ticks if int(t["new_target"])]
        assert [int(t["seq"]) for t in select] == list(range(1, 41))
        assert all(
            ticks[r["feedback_sequence"] - 1]["seq"] == str(r["prior_action"])
            for r in rows
        )
        assert all(
            b["feedback_sequence"] > a["feedback_sequence"]
            for a, b in zip(rows, rows[1:])
        )
        active = [
            r
            for r in rows
            if any(
                int(t["start_ns"]) <= r["read_ns"] < int(t["end_ns"]) for t in checks
            )
        ]
        assert len(active) > 0
        gap = np.diff([int(t["tick_ns"]) for t in ticks]) / 1e6

        def stats(x):
            return dict(
                zip(
                    ["min", "median", "p95", "p99", "max"],
                    np.percentile(x, [0, 50, 95, 99, 100]).tolist(),
                )
            )

        summary = dict(
            scenario=SID,
            actor=pi.sha256,
            actions=len(rows),
            acknowledged=len(select),
            ticks=len(ticks),
            feedback_reads_during_geometry=len(active),
            rate_hz=1000 / gap.mean(),
            tick_ms=stats(gap),
            intervals_over_1_5ms=int(sum(gap > 1.5)),
            intervals_over_2ms=int(sum(gap > 2)),
            update_us=stats([int(t["otg_ns"]) / 1000 for t in ticks]),
            new_target_update_us=stats([int(t["otg_ns"]) / 1000 for t in select]),
            geometry_ms=stats([float(t["duration_ms"]) for t in checks]),
            geometry_points=int(checks[0]["points"]),
            age_read_ms=stats([r["age_read_ms"] for r in rows]),
            age_issue_ms=stats([r["age_issue_ms"] for r in rows]),
            decision_interval_ms=stats(np.diff([r["issued_ns"] for r in rows]) / 1e6),
            feedback_to_accept_tick_end_ms=stats(
                [
                    (int(t["published_ns"]) - r["feedback_ns"]) / 1e6
                    for r, t in zip(rows, select)
                ]
            ),
        )
        (OUTPUT / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(summary, indent=2))
    finally:
        if proc and proc.poll() is None:
            proc.kill()
            proc.wait()
        if worker.is_alive():
            worker.terminate()
            worker.join()
        env.close()


if __name__ == "__main__":
    main()
