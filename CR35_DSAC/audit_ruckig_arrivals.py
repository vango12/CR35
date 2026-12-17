"""Reconstruct validated end states and densely check the additional braking segment."""
import argparse
import atexit
import io
import math
from pathlib import Path
import subprocess
from concurrent.futures import ProcessPoolExecutor, as_completed

from evaluate_ruckig import (OUT, ROOT, V5, LONG, SENSOR, BASELINE, Policy, RuckigEnv, DT,
                             sha, read, save, write_csv, verify, DLL)
from cr35_env import _quat_error
import numpy as np

ENV = None
POLICIES = {}
STOP = ROOT.parent/'build/controller/Release/cr35_stop_replay.exe'


def setup(root):
    global ENV, POLICIES
    POLICIES = {'B':Policy(BASELINE), 'C':Policy(root/'tune/actor.pt')}
    POLICIES['D'] = POLICIES['C']
    ENV = RuckigEnv(seed=767)
    atexit.register(ENV.close)


def reconstruct(group, scenario, row):
    # Full 1 ms sweep results already exist. Rebuild only the policy boundary states for
    # successful cases. Verify the exact arrival metrics before appending any stop samples.
    env = ENV
    env.delay_steps = SENSOR['delay_steps'] if group == 'D' else 0
    env.noise_m = SENSOR['noise_m'] if group == 'D' else 0.
    obs, _ = env.reset(options={'scenario':scenario})
    actions = []
    for k in range(1, row['steps']+1):
        action = POLICIES[group](obs)
        actions.append(action)
        sample = env.controller.advance(action)[-1]
        env.joints = sample[0].copy()
        env.joint_velocities = sample[1].copy()
        env._set_robot_configuration(env.joints)
        env._set_human_pose(env.human_phase + k * 100 * DT, env.human_base_position)
        points = env._human_keypoints()
        env.human_keypoint_velocity = (points - env.previous_human_keypoints) / (100*DT)
        env.previous_human_keypoints = points
        env.step_count = k
        env.previous_action = action.copy()
        obs = env.observe(env._build_true_observation())
    ee, orientation = env._robot_pose()
    actual = [float(np.linalg.norm(ee-env.goal_position))*1000,
              math.degrees(_quat_error(orientation,env.goal_orientation)),float(abs(sample[1]).max())]
    expected = [row[k] for k in ('position_mm','orientation_deg','end_speed_rad_s')]
    np.testing.assert_allclose(actual,expected,atol=1e-8,rtol=0)
    return np.array(actions),sample[:3],float(np.max(np.abs(np.subtract(actual,expected))))


def check_stop(group, scenario, folder, row):
    actions, last, diff = reconstruct(group, scenario, row)
    env = ENV
    body = [*env.initial_joints, *env.lower_limits, *env.upper_limits, len(actions),
            *actions.astype(float).ravel()]
    proc = subprocess.run([str(STOP)], input=' '.join(map(str,body)), capture_output=True, text=True,
                          check=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
    replayed = np.loadtxt(io.StringIO(proc.stdout)).reshape(-1,3,6)
    np.testing.assert_allclose(replayed[0], last, atol=1e-10, rtol=0)
    if np.max(abs(replayed[-1,1:])) > 1e-8:
        raise RuntimeError('failed to stop')
    contact = ''
    min_gap = math.inf
    for k,sample in enumerate(replayed):
        env._set_robot_configuration(sample[0])
        env._set_human_pose(env.human_phase + (len(actions)*100+k)*DT, env.human_base_position)
        min_gap = min(min_gap, float(env._capsule_features(env._human_keypoints())[0].min()))
        if env._is_collision():
            contact = env.last_hit
            break
    ee,orientation = env._robot_pose()
    pos = float(np.linalg.norm(ee-env.goal_position))*1000
    angle = math.degrees(_quat_error(orientation,env.goal_orientation))
    result = dict(group=group,scenario_id=scenario['scenario_id'], arrival_s=len(actions)/10,
                  speed_at_arrival_rad_s=float(abs(last[1]).max()), brake_ms=len(replayed)-1,
                  checked_ms=k, contact=contact, position_mm=pos, orientation_deg=angle,
                  min_braking_gap_m=min_gap, inside_tolerance=not contact and pos<=3 and angle<=2,
                  arrival_metric_difference=diff, peak_replay_difference=float(np.max(abs(replayed[0]-last))))
    save(folder/f"{group}_{scenario['scenario_id']}.json",result)
    return result


def audit(root, split, groups, workers):
    verify()
    parent = root if split == 'validation' else root/'holdout'
    folder = parent/'braking'
    folder.mkdir(parents=True,exist_ok=True)
    cases = read(V5/f'data/{split}.json')
    jobs = []
    for group in groups:
        source = parent/group
        spec = read(source/'protocol.json')
        model = BASELINE if group=='B' else root/'tune/actor.pt'
        if spec['model'] != sha(model) or spec['dll'] != sha(DLL):
            raise ValueError('changed simulator or checkpoint')
        protocol = dict(exe=sha(STOP),evaluation=sha(source/'protocol.json'),
                        source=sha(__file__),rows=sha(source/'episodes.csv'))
        stamp = folder/f'{group}_protocol.json'
        if stamp.exists() and read(stamp) != protocol:
            raise ValueError('changed braking replay settings')
        save(stamp,protocol)
        expected = read(source/'summary.json')['overall']['successes']
        group_jobs = []
        for r in cases:
            scenario = r['scenario']
            row = read(source/f"{scenario['scenario_id']}.json")
            if row['success']:
                group_jobs.append((group,scenario,folder,row))
        if len(group_jobs)!=expected:
            raise ValueError('incomplete source')
        jobs.extend(group_jobs)
    pending = [job for job in jobs if not (folder/f"{job[0]}_{job[1]['scenario_id']}.json").exists()]
    if pending:
        with ProcessPoolExecutor(max_workers=workers,initializer=setup,initargs=(root,)) as pool:
            tasks = [pool.submit(check_stop, *job) for job in pending]
            for i,future in enumerate(as_completed(tasks),1):
                future.result()
                if i%25==0:
                    print(split, i, '/', len(pending), flush=True)
    for group in groups:
        rows = [read(f) for f in sorted(folder.glob(group+'_70*.json'))]
        if len(rows) != read(parent/group/'summary.json')['overall']['successes']:
            raise ValueError('incomplete brake data')
        write_csv(folder/f'{group}.csv',rows)
        stats = dict(n=len(rows), stopped_inside=sum(r['inside_tolerance'] for r in rows),
                     contacts=sum(bool(r['contact']) for r in rows),
                     mean_brake_ms=float(np.mean([r['brake_ms'] for r in rows])),
                     max_brake_ms=max(r['brake_ms'] for r in rows),
                     max_replay_diff=max(r['peak_replay_difference'] for r in rows),
                     max_arrival_diff=max(r['arrival_metric_difference'] for r in rows))
        print(split,group,stats,flush=True)
        save(folder/f'{group}_summary.json', stats)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--split',choices=['validation','test'],default='validation')
    parser.add_argument('--groups',nargs='+',choices=['B','C','D'],default=list('BCD'))
    parser.add_argument('--workers',type=int,default=3)
    args = parser.parse_args()
    audit(args.output,args.split,args.groups,args.workers)
