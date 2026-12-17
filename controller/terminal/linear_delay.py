"""Replay the unchanged linear DSAC environment with only the skeleton delayed."""

from cohort import OUT, selected, manifest, sha
from concurrent.futures import ProcessPoolExecutor
import atexit
import numpy as np
from cr35_ruckig_env import Task, default_cfg, read, save, verify
import evaluate_ruckig as ev
from cr35_runtime.policy_inference import BASELINE, Policy


class DelayedLinear(Task):
    def __init__(self):
        cfg = default_cfg()
        cfg.update(baseline_motion_samples=100, adaptive_samples=False)
        super().__init__(767, cfg)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        self.history = [self._human_keypoints()]
        return obs, info

    def step(self, action):
        obs, reward, done, trunc, info = super().step(action)
        self.history.append(self._human_keypoints())
        i = max(0, len(self.history) - 1 - self.delay)
        points = self.history[i]
        velocity = (points - self.history[max(0, i - 1)]) * 10.0
        gap, direction, _ = self._capsule_features(points)
        obs[18:39] = np.clip(points.ravel() / 2.5, -1, 1)
        obs[39:60] = np.clip(velocity.ravel() / 2.5, -1, 1)
        obs[60:67] = np.clip(gap / self.capsule_config["distance_scale_m"], -1, 1)
        obs[67:88] = direction.ravel()
        return obs, reward, done, trunc, info


def init():
    ev.ENV = DelayedLinear()
    atexit.register(ev.ENV.close)
    ev.POLICY = Policy(BASELINE)
    ev.TRACE_IDS = {r["scenario"]["scenario_id"] for r in selected()[0]}


def replay(job):
    rec, delay = job
    ev.ENV.delay = delay
    folder = OUT / f"linear_{delay*100}"
    folder.mkdir(exist_ok=True)
    row = ev.evaluate(rec, folder)
    return delay, row["scenario_id"], row["success"], row["collision_type"]


if __name__ == "__main__":
    verify()
    if read(OUT / "cohort.json") != manifest():
        raise ValueError("changed cohort")
    jobs = [(r, d) for d in [1, 2] for r in selected()[0]]
    with ProcessPoolExecutor(max_workers=3, initializer=init) as pool:
        for item in pool.map(replay, jobs):
            print(item, flush=True)
