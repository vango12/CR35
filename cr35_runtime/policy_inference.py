"""CPU inference for the frozen CR35 v5 actor, in normalized J1..J6 order."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

FORMAL = Path(__file__).resolve().parents[1] / 'CR35_DSAC' / 'runs' / 'joint_delta_avoidance_v1' / 'formal'
BASELINE = FORMAL / 'long500k' / 'run' / 'actor_020000.pt'
CONTRACT = FORMAL / 'v5' / 'selected' / 'contract.json'
BASELINE_SHA = '3ae818911378f10c2ed9a4b6c8c5780adefdffd63463d183c4dd298302ed9db3'
KEYPOINTS = ['head', 'left_shoulder', 'right_shoulder', 'left_elbow', 'right_elbow',
             'left_hand', 'right_hand']


def check_contract(contract):
    expected = dict(robot_model='CR35-35/2.2C', action_mode='joint_delta',
                    action_unit='normalized', action_dimension=6, observation_dimension=95,
                    control_hz=10, keypoint_order=KEYPOINTS, action_low=[-1] * 6, action_high=[1] * 6,
                    observation_layout='q6_dq6_pose_error6_keypoints21_velocity21_gap7_direction21_action6_remaining1')
    for key, value in expected.items():
        if contract.get(key) != value:
            raise ValueError('incompatible policy field ' + key)
    scale = np.asarray(contract['action_scale_rad'])
    if scale.shape != (6,) or not np.allclose(scale, .03, rtol=0, atol=1e-8):
        raise ValueError('expected 0.03 rad per normalized action')


class Policy:
    def __init__(self, checkpoint=BASELINE):
        import torch
        sys.path.insert(0, str(FORMAL / 'v5'))
        from index import get_actor
        self.contract = json.loads(CONTRACT.read_text(encoding='utf-8-sig'))
        check_contract(self.contract)
        path = Path(checkpoint)
        self.sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        if path.resolve() == BASELINE.resolve():
            if self.sha256 != BASELINE_SHA:
                raise ValueError('20k actor checksum mismatch')
        else:
            meta = json.loads(path.with_suffix('.json').read_text(encoding='utf-8-sig'))
            if self.sha256 != meta['sha256'] or meta['parent_sha256'] != BASELINE_SHA:
                raise ValueError('fine-tuned actor checksum mismatch')
            check_contract(meta['contract'])
        self.model = get_actor(path)
        if self.model.mean.architecture != self.contract['architecture']:
            raise ValueError('actor architecture mismatch')
        self.torch = torch

    def __call__(self, observation):
        obs = np.asarray(observation, dtype=np.float32)
        if obs.shape != (95,) or not np.isfinite(obs).all():
            raise ValueError('invalid CR35 observation')
        with self.torch.inference_mode():
            action = self.model(self.torch.from_numpy(obs)[None])[0, :6].tanh().numpy()
        if action.shape != (6,) or not np.isfinite(action).all():
            raise ValueError('invalid DSAC output')
        return action
