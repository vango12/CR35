"""Two-process Windows smoke/fault test. Does not instantiate the xCore SDK."""
import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time
import uuid

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from cr35_runtime.shared_memory import Channels, PHASES


def run(exe, mode):
    name = 'test_' + uuid.uuid4().hex
    proc = subprocess.Popen([str(exe), name], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, creationflags=subprocess.CREATE_NO_WINDOW)
    try:
        if proc.stdout.readline().strip() != 'READY':
            raise RuntimeError(proc.stderr.read())
        dll = exe.resolve().with_name('cr35_ipc.dll')
        with Channels(name, dll=dll) as bridge:
            try:
                with Channels(name, dll=dll):
                    raise AssertionError('second writer was accepted')
            except RuntimeError:
                pass
            if bridge.read().phase != PHASES.index('waiting'):
                raise AssertionError('missing initial state')
            begin = bridge.now_ns()
            states = []
            ack = []
            published = []
            for seq in range(1, 11):
                when = begin + (seq - 1) * 100_000_000
                while bridge.now_ns() < when:
                    time.sleep(.0005)
                stamp = bridge.now_ns()
                published.append(stamp)
                pos = [0.01 * i for i in range(21)]
                vel = [-0.005 * i for i in range(21)]
                if mode != 'human_timeout' or seq == 1:
                    bridge.human(seq, stamp, pos, vel, valid=not (mode == 'invalid' and seq == 6))
                bridge.action(seq, [.7, -.4, .2, -.3, .1, -.05])
                if seq == 1:
                    try:
                        bridge.action(seq, [0] * 6)
                        raise AssertionError('duplicate accepted')
                    except ValueError:
                        pass
                if (mode == 'invalid' and seq == 6) or (mode == 'human_timeout' and seq == 6):
                    break
                deadline = time.monotonic() + .085
                while time.monotonic() < deadline:
                    state = bridge.read(max_age_ms=100)
                    if state and state.action_sequence == seq:
                        break
                    time.sleep(.0005)
                else:
                    raise AssertionError(f'no acknowledgement for {seq}')
                ack.append((state.time_ns-stamp)/1e6)
                states.append(state)
            stdout, stderr = proc.communicate(timeout=5)
            if proc.returncode:
                raise RuntimeError(stderr)
            final = bridge.read()
            if final.phase != PHASES.index('stopped') or not final.valid:
                raise AssertionError('missing stop state')
            if max(map(abs, final.velocity)) > 1e-8 or max(map(abs, final.acceleration)) > 1e-8:
                raise AssertionError('braking did not finish')
            if final.position[0] <= .4 or final.position[1] >= .4:
                raise AssertionError('incorrect axis order or missing motion')
            if mode == 'action_timeout' and ('target_stale' not in stdout or final.action_sequence != 10):
                raise AssertionError(stdout)
            if mode != 'action_timeout' and 'stop_requested' not in stdout:
                raise AssertionError(stdout)
            if 'human_z=0.2 human_v=-0.1' not in stdout:
                raise AssertionError('human keypoint layout')
            if any(x.sequence >= y.sequence for x, y in zip(states,states[1:])):
                raise AssertionError('feedback sequence did not advance')
            if not any(any(s.acceleration) for s in states):
                raise AssertionError('no measured acceleration data')
            if bridge.read(max_age_ms=0) is not None:
                raise AssertionError('expired feedback accepted')
            ticks = int(re.search(r'ticks=(\d+)', stdout)[1])
            duration = int(re.search(r'interval_ns=(\d+)', stdout)[1]) / 1e9
            command_age = float(re.search(r'max_command_age_ms=([\d.eE+-]+)', stdout)[1])
            return dict(case=mode, sent=len(published), acknowledged=len(states),
                        feedback_frames=ticks, approx_hz=round((ticks-1)/duration, 2),
                        max_cpp_command_age_ms=command_age, max_observed_feedback_age_from_issue_ms=max(ack),
                        max_interval_us=float(re.search(r'longest_us=([\d.eE+-]+)', stdout)[1]),
                        summary=stdout.strip())
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--exe', type=Path, default=ROOT/'build/controller/Release/cr35_ipc_simulation.exe')
    parser.add_argument('--output', type=Path)
    args = parser.parse_args()
    results = [run(args.exe, mode) for mode in ('action_timeout','invalid','human_timeout')]
    print(json.dumps(results, indent=2))
    if args.output:
        args.output.write_text(json.dumps(results, indent=2), encoding='utf-8')
    print('PASS IPC')
