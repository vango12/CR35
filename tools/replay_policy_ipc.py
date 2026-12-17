"""Short 10 Hz DSAC / Windows mapped-memory closed loop against a simulated plant only."""
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT/'CR35_DSAC')]
from cr35_runtime.shared_memory import Channels, PHASES
from cr35_runtime.policy_inference import Policy
from cr35_ruckig_env import Task, records, save


def latest(bridge):
    for _ in range(20):
        state = bridge.read(max_age_ms=40)
        if state:
            return state
        time.sleep(.001)
    raise TimeoutError('no fresh feedback')


def run(env):
    case = records('validation')[0]['scenario']
    pi = Policy()
    initial, _ = env.reset(options={'scenario':case})
    pi(initial)  # Warm up before starting the two clocks.
    session = 'policy_' + uuid.uuid4().hex
    exe = ROOT/'build/controller/Release/cr35_ipc_simulation.exe'
    proc = subprocess.Popen([str(exe), session, *map(str, env.joints)], text=True,
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        if proc.stdout.readline().strip() != 'READY':
            raise RuntimeError(proc.stderr.read())
        rows = []
        with Channels(session) as bridge:
            start = bridge.now_ns()
            for k in range(20):
                deadline = start + k*100_000_000
                while bridge.now_ns() < deadline:
                    time.sleep(.0005)
                state = latest(bridge)
                if state.action_sequence != k or state.phase != int(k > 0):
                    raise RuntimeError('missed action or unexpected phase')
                env.joints = np.asarray(state.position).copy()
                env.joint_velocities = np.asarray(state.velocity).copy()
                env._set_robot_configuration(env.joints)
                stamp = bridge.now_ns()
                env._set_human_pose(env.human_phase + (stamp-start)*1e-9, env.human_base_position)
                points = env._human_keypoints()
                env.human_keypoint_velocity = ((points-prev) / ((stamp-last)*1e-9)
                                               if k else np.zeros_like(points))
                prev, last = points, stamp
                env.step_count = k
                obs = env._build_true_observation()
                if env._is_collision():
                    raise RuntimeError('contact on feedback frame')
                bridge.human(k+1, stamp, points.ravel(), env.human_keypoint_velocity.ravel())
                action = pi(obs)
                issued = bridge.now_ns()
                bridge.action(k+1, action, issued)
                env.previous_action = action.copy()
                rows.append(dict(action_sequence=k+1, robot_sequence=state.sequence,
                                 feedback_ns=state.time_ns, capture_ns=stamp, issued_ns=issued,
                                 q=list(state.position), dq=list(state.velocity),
                                 ddq=list(state.acceleration), action=action.tolist()))
            stdout, stderr = proc.communicate(timeout=5)
            final = bridge.read()
            if proc.returncode or not final or not final.valid or final.action_sequence != len(rows):
                raise RuntimeError(stderr or stdout)
            if PHASES[final.phase] != 'stopped' or 'target_stale' not in stdout:
                raise RuntimeError(stdout)
            if max(map(abs,final.velocity)) > 1e-8 or max(map(abs,final.acceleration)) > 1e-8:
                raise AssertionError('nonzero terminal velocity or acceleration')
            if len({tuple(r['action']) for r in rows}) < 10:
                raise AssertionError('insufficient action variation')
            intervals = np.diff([r['issued_ns'] for r in rows])/1e6
            report = dict(plant='offline ideal reference', scenario_id=case['scenario_id'],
                          policy_sha256=pi.sha256, acknowledged=final.action_sequence,
                          interval_ms=[float(x) for x in (intervals.min(), intervals.mean(), intervals.max())],
                          final_phase=PHASES[final.phase], simulator=stdout.strip(), records=rows)
            print(json.dumps({k:v for k,v in report.items() if k!='records'}, indent=2))
            if len(sys.argv) == 2:
                save(Path(sys.argv[1]), report)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


if __name__ == '__main__':
    task = Task()
    try:
        run(task)
    finally:
        task.close()
