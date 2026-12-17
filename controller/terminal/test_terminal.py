"""Cross-check task frame, per-tick continuity, pose convergence and braking."""

import sys
from cohort import selected, ROOT
from planner import Planner, DLL
from cr35_ruckig_env import Task, Controller
from cr35_env import _orientation_vector
import numpy as np


def main(dll):
    p = Planner(dll)
    env = Task()
    old = Controller()
    try:
        for rec in selected()[0]:
            obs, _ = env.reset(options={"scenario": rec["scenario"]})
            p.reset(env)
            q = env.joints.copy()
            zero = np.zeros(6)
            x = np.array([q, zero, zero])
            u = np.array([1.0, -0.2, 0.23, 0.12, -0.54, 0.7])
            track, brake, _, d = p.plan(x, u, 3)
            np.testing.assert_allclose(d[8:14], q + 0.03 * u, atol=1e-13)
            np.testing.assert_allclose(d[14:20], 0.15 * u, atol=1e-13)
            np.testing.assert_allclose(
                d[:2],
                [np.linalg.norm(obs[12:15]) * 2.5, np.linalg.norm(obs[15:18]) * np.pi],
                atol=2.0e-6,
            )
            assert abs(track[-1, 1]).max() > 1.0e-4 and abs(track[-1, 2]).max() > 1.0e-4
            np.testing.assert_allclose(brake[-1, 1:3], 0.0, atol=1.0e-7)
            np.testing.assert_array_equal(p.plan(track[-1, :3], zero, 4)[1], brake)
            old.reset(q, *p.bounds)
            for action in (u, -u, 0.4 * u, zero):
                block = p.plan(x, action, 0)[0]
                np.testing.assert_allclose(
                    block, old.advance(action), atol=1.0e-10, rtol=0.0
                )
                x = block[-1, :3]
            # Synthetic pose generated with PyBullet, never a stored IK label.
            qf = q + np.array([0.008, -0.005, 0.006, 0.01, -0.01, 0.004])
            env._set_robot_configuration(qf)
            pos, rot = env._robot_pose()
            p.goal = np.r_[pos, rot]
            _, _, end, d = p.plan(np.array([q, zero, zero]), zero, 3)
            assert d[6] and len(end) > 0
            np.testing.assert_allclose(end[-1, 1:3], 0.0, atol=1.0e-7)
            env._set_robot_configuration(end[-1, 0])
            xyz, r = env._robot_pose()
            assert (
                np.linalg.norm(pos - xyz) < 0.0003
                and np.linalg.norm(_orientation_vector(r, rot)) < 0.002
            )
        for arg in [np.full(6, np.nan), np.full(6, 1.01)]:
            try:
                p.plan(x, arg, 3)
            except ValueError:
                continue
            raise AssertionError("bad action accepted")
        p.goal[3:] = 0.0
        try:
            p.plan(x, u, 3)
        except ValueError:
            pass
        else:
            raise AssertionError("bad quaternion accepted")
    finally:
        old.close()
        env.close()
    print("PASS 20 frames, IK, 80 legacy blocks, nonzero motion, braking, rejection")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else DLL)
