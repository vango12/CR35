"""Dense independent replay of research cases with contact during braking."""
import argparse
import io
import math
from pathlib import Path
import subprocess

import numpy as np
from evaluate_ruckig import OUT, ROOT, V5, SENSOR, BASELINE, Policy, RuckigEnv, read, write_csv, replay
from cr35_env import _quat_error


def inspect(env, policy, case, group, folder):
    sid = case['scenario_id']
    original = read(folder/group/f'{sid}.json')
    brake = read(folder/'braking'/f'{group}_{sid}.json')
    row, data = replay(env, case, policy)
    if not row['success'] or row['steps'] != original['steps'] or row['sweep_checks'] != row['steps']*100:
        raise ValueError('inconsistent dense arrival')
    np.testing.assert_allclose([row['position_mm'],row['orientation_deg'],row['min_capsule_m']],
                               [original['position_mm'],original['orientation_deg'],original['min_capsule_m']],
                               atol=1e-9,rtol=0)
    body = [*env.initial_joints, *env.lower_limits, *env.upper_limits, row['steps'],
            *data['actions'].astype(float).ravel()]
    exe = ROOT.parent/'build/controller/Release/cr35_stop_replay.exe'
    proc = subprocess.run([str(exe)], input=' '.join(map(str,body)), capture_output=True, text=True,
                          check=True, timeout=20, creationflags=subprocess.CREATE_NO_WINDOW)
    samples = np.loadtxt(io.StringIO(proc.stdout)).reshape(-1,3,6)
    np.testing.assert_allclose(samples[0], env.blocks[-1][-1,:3], atol=1e-10, rtol=0)
    rows = []
    for k,sample in enumerate(samples):
        env._set_robot_configuration(sample[0])
        env._set_human_pose(env.human_phase + (row['steps']*100+k)*.001, env.human_base_position)
        hit = env._is_collision(full=True)
        ee,orientation = env._robot_pose()
        gap = float(env._capsule_features(env._human_keypoints())[0].min())
        rows.append(dict(group=group, scenario_id=sid, brake_tick=k, time_s=row['seconds']+k/1000,
                         position_mm=1000*float(np.linalg.norm(ee-env.goal_position)),
                         orientation_deg=math.degrees(_quat_error(orientation,env.goal_orientation)),
                         contact=env.last_hit, min_capsule_m=gap,
                         **{f'q{i+1}':q for i,q in enumerate(sample[0])}))
        if hit:
            break
    if k!=brake['checked_ms'] or env.last_hit!=brake['contact']:
        raise AssertionError('contact did not reproduce')
    np.savez_compressed(folder/'braking'/f'{group}_{sid}_dense.npz', **data,
                        controller_q_v_a_j=np.concatenate(env.blocks), braking_q_v_a=samples[:k+1])
    print(group,sid,row['sweep_checks'],k,env.last_hit,flush=True)
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path, default=OUT)
    parser.add_argument('--groups',nargs='+',default=['B','C','D'])
    args = parser.parse_args()
    cases = {r['scenario']['scenario_id']:r['scenario'] for r in read(V5/'data/test.json')}
    folder = args.output/'holdout'
    for group in args.groups:
        ids = [read(f)['scenario_id'] for f in sorted((folder/'braking').glob(f'{group}_70*.json'))
               if read(f)['contact']]
        if not ids:
            continue
        pi = Policy(BASELINE if group=='B' else args.output/'tune/actor.pt')
        env = RuckigEnv(seed=767,trace=True,**(SENSOR if group=='D' else {}))
        try:
            rows = []
            for sid in ids:
                rows.extend(inspect(env,pi,cases[sid],group,folder))
            write_csv(folder/'braking'/f'{group}_contacts.csv',rows)
        finally:
            env.close()


if __name__ == '__main__':
    main()
