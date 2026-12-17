"""Replay E inputs serially. Wall times exclude virtual plant stepping and disk IO."""

import time
import numpy as np
from run import RESULT, exp, read, selected, folder, get_planner, sha, dll
from verify_results import write_csv
from cr35_env import JOINT_LIMIT_RAD, JOINT_MAX_SPEED_RAD_S


def replay():
    assert sha(dll("E")) == read(RESULT / "protocol.json")["binaries"]["E"]
    exp.init()
    env = exp.env
    ctrl = get_planner("E")
    clock = time.perf_counter_ns
    rows = []
    for lag in [0, 100, 200]:
        for rec in selected()[0]:
            s = rec["scenario"]
            sid = s["scenario_id"]
            file = folder(RESULT, "E", lag) / f"{sid}.npz"
            meta = read(file.with_suffix(".json"))
            assert meta["trace_sha256"] == sha(file)
            with np.load(file) as z:
                y, log, obs, truth, q0 = [
                    z[k]
                    for k in (
                        "q_v_a_j",
                        "decision",
                        "observations",
                        "truth_keypoints",
                        "initial_q",
                    )
                ]
            assert len(y) == meta["samples"] and len(log) == (len(y) + 99) // 100
            np.testing.assert_array_equal(log[:, 0], np.arange(len(log)) * 100)
            env.reset(options={"scenario": s})
            ctrl.reset(env)
            state = np.concatenate(
                [np.array([[q0, np.zeros(6), np.zeros(6)]]), y[:, :3]]
            )
            starts = state[log[:, 0].astype(int)]
            np.testing.assert_allclose(
                obs[:, :6], starts[:, 0] / JOINT_LIMIT_RAD, atol=1.0e-7
            )
            np.testing.assert_allclose(
                obs[:, 6:12], starts[:, 1] / JOINT_MAX_SPEED_RAD_S, atol=1.0e-7
            )
            if not rows:
                for _ in range(12):
                    ctrl.plan(starts[0], exp.policy(obs[0]), 3)
            tail = None
            for i, b in enumerate(log):
                t = int(b[0])
                x = state[t]
                env.joints = x[0].copy()
                env.joint_velocities = x[1].copy()
                env.step_count = i
                if i:
                    env.previous_action = log[i - 1, 3:9].astype("f")
                env._set_robot_configuration(x[0])
                env._set_human_pose(
                    env.human_phase + t * 0.001, env.human_base_position
                )
                t0 = clock()
                ob, xyz, vel, age = exp.observe(truth[: i + 1], lag // 100)
                t1 = clock()
                u = exp.policy(ob)
                t2 = clock()
                track, br, final, diag = ctrl.plan(x, u, 3)
                t3 = clock()
                active = tail is not None
                candidate = tail if active else (final if diag[6] else None)
                reject = (
                    exp.terminal_clear(candidate, xyz, vel, age, not active)
                    if candidate is not None
                    else ""
                )
                if reject:
                    tail = None
                    block = ctrl.plan(x, np.zeros(6), 4)[1][:100]
                    if len(block) < 100:
                        pad = np.zeros((100 - len(block), 4, 6))
                        pad[:, 0] = block[-1, 0]
                        block = np.concatenate([block, pad])
                    phase = 2
                elif candidate is not None:
                    block = candidate[:100]
                    tail = candidate[100:]
                    phase = 1
                else:
                    block = track
                    phase = 0
                t4 = clock()
                np.testing.assert_array_equal(obs[i], ob)
                np.testing.assert_array_equal(u, b[3:9])
                np.testing.assert_allclose(diag, b[9:35], atol=1e-10, rtol=0)
                assert phase == b[1]
                n = min(len(block), len(y) - t)
                np.testing.assert_array_equal(block[:n], y[t : t + n])
                delta = b[17:23] - x[0]
                moved = state[t + n, 0] - x[0]
                err = moved - delta
                tracking = phase == 0 and n == 100
                rows.append(
                    dict(
                        scenario_id=sid,
                        delay_ms=lag,
                        start_ms=t,
                        phase=phase,
                        ticks=n,
                        age_ms=round(age * 1000),
                        local_duration_ms=round(diag[2] * 1000) if tracking else "",
                        progress=(
                            float(moved @ delta / (delta @ delta)) if tracking else ""
                        ),
                        cos=(
                            float(
                                moved
                                @ delta
                                / (np.linalg.norm(moved) * np.linalg.norm(delta))
                            )
                            if tracking
                            else ""
                        ),
                        rmse_rad=float(np.sqrt(np.mean(err**2))) if tracking else "",
                        max_axis_error_rad=float(abs(err).max()) if tracking else "",
                        v_end_max=float(abs(state[t + n, 1]).max()),
                        a_end_max=float(abs(state[t + n, 2]).max()),
                        observation_ms=(t1 - t0) * 1e-6,
                        actor_ms=(t2 - t1) * 1e-6,
                        planner_ms=(t3 - t2) * 1e-6,
                        checks_ms=(t4 - t3) * 1e-6,
                        total_ms=(t4 - t0) * 1e-6,
                    )
                )
        print("replayed", lag, len(rows), flush=True)
    write_csv(RESULT / "E" / "timing.csv", rows)
    for name, z in [("all", rows)] + [
        (str(p), [r for r in rows if r["phase"] == p]) for p in range(3)
    ]:
        print(name, len(z), "over100", sum(r["total_ms"] > 100 for r in z))
        for k in ("observation_ms", "actor_ms", "planner_ms", "checks_ms", "total_ms"):
            print(k, np.percentile([r[k] for r in z], [50, 95, 99, 100]))


if __name__ == "__main__":
    replay()
