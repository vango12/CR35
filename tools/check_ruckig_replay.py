"""Verify the current C++ build against saved controller samples and observation timestamps."""
from pathlib import Path
import sys
import hashlib
import json
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'CR35_DSAC'))
from cr35_ruckig_env import Controller, DLL, read
from cr35_env import JOINT_LIMIT_RAD


def audit(folder):
    controller = Controller()
    count = 0
    largest = 0.
    try:
        for group in 'BCD':
            traces = sorted((folder/group).glob('70*.npz'))
            if len(traces) != 4:
                raise ValueError('expected four saved scenarios per group')
            for trace in traces:
                with np.load(trace,allow_pickle=False) as data:
                    controller.reset(data['initial_joints'], -JOINT_LIMIT_RAD, JOINT_LIMIT_RAD)
                    result = np.concatenate([controller.advance(action)[:n]
                                             for action,n in zip(data['actions'],data['cycle_counts'])])
                    original = data['controller_q_v_a_j']
                    np.testing.assert_allclose(result,original,atol=1e-10,rtol=0)
                    np.testing.assert_allclose(result[np.cumsum(data['cycle_counts'])-1,0],
                                               data['joint_trajectory'][1:],atol=1e-10,rtol=0)
                    np.testing.assert_allclose(data['time_s'], np.arange(1,len(result)+1)*.001)
                    np.testing.assert_allclose(data['goal_rad'],data['joint_trajectory'][:-1]+
                                               .03*data['actions'].astype(float),rtol=0,atol=1e-10)
                    obs = data['observations']
                    if group == 'D':
                        rng = np.random.default_rng([767,int(trace.stem)])
                        sensed = data['human_keypoints'].copy()
                        for points in sensed:
                            points += rng.normal(0.,.005,points.shape)
                        sensed = np.concatenate([sensed[:1],sensed[:-1]])
                        np.testing.assert_allclose(obs[:,18:39],np.clip(sensed.reshape(len(obs),21)/2.5,-1,1),
                                                   atol=1e-6)
                        velocity = np.diff(sensed,axis=0,prepend=sensed[:1])*10
                        np.testing.assert_allclose(obs[:,39:60],np.clip(velocity.reshape(len(obs),21)/2.5,-1,1),
                                                   atol=1e-6)
                    largest = max(largest,float(abs(result-original).max()))
                    count += len(result)
    finally:
        controller.close()
    result = dict(traces=12, samples=count, max_abs_difference=largest,
                  experiment_dll=read(folder/'B/protocol.json')['dll'],
                  current_dll=hashlib.sha256(DLL.read_bytes()).hexdigest())
    print(result)
    (folder/'replay_check.json').write_text(json.dumps(result,indent=2),encoding='utf8')


if __name__ == '__main__':
    audit(ROOT/'CR35_DSAC/runs/ruckig_comparison')
