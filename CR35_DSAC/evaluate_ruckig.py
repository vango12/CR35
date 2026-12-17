"""Run paired simulations on frozen v5 validation scenes, with one process per worker."""
import argparse
import atexit
import csv
import json
import os
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import sys
import time

for name in ('MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[name] = '1'
import numpy as np
from cr35_ruckig_env import (ROOT, V5, LONG, DLL, DT, LIMITS, Task, RuckigEnv, default_cfg,
                             read, save, sha, verify, records, ref, replay, separation)
sys.path.insert(0, str(ROOT.parent))
from cr35_runtime.policy_inference import Policy, BASELINE, CONTRACT
from common import write_csv

OUT = ROOT / 'runs' / 'ruckig_comparison'
SENSOR = dict(delay_steps=1, noise_m=0.005)
TRACE_IDS = {701000000, 701000030, 701000066, 701000103}
ENV = None
POLICY = None


def setup(group, model):
    global ENV, POLICY
    POLICY = Policy(model)
    if group in ('A', 'A_dense'):
        config = default_cfg()
        if group == 'A_dense':
            config.update(baseline_motion_samples=100, adaptive_samples=False)
        ENV = Task(767, config)
    else:
        ENV = RuckigEnv(seed=767, trace=True, **(SENSOR if group == 'D' else {}))
    atexit.register(ENV.close)


def linear_samples(trace):
    # 1 ms grid for piecewise linear interpolation. Retain the exact fractional contact time separately.
    q = trace['joint_trajectory']
    counts = np.rint(trace['step_fraction'] * 100).astype(int).clip(1, 100)
    positions = np.concatenate([np.linspace(start, end, n+1)[1:]
                                for start, end, n in zip(q, q[1:], counts)])
    velocities = np.diff(positions, axis=0, prepend=q[:1]) / DT
    accelerations = np.diff(velocities, axis=0, prepend=np.zeros((1, 6))) / DT
    jerk = np.diff(accelerations, axis=0, prepend=np.zeros((1, 6))) / DT
    return np.stack([positions, velocities, accelerations, jerk], axis=1), counts


def evaluate(record, folder):
    scenario = record['scenario']
    row, trace = replay(ENV, scenario, POLICY, True, True)
    row.update(separation(trace['link_xyz'], ref(ENV, record)))
    row['pose_success'] = row['success']
    if row['must_bypass'] and not row['spatial']:
        row['success'] = False
    if isinstance(ENV, RuckigEnv):
        samples = np.concatenate(ENV.blocks)
        counts = np.array([len(b) for b in ENV.blocks])
        if len(samples) != row['sweep_checks']:
            raise RuntimeError('missed substep contact checks')
    else:
        samples, counts = linear_samples(trace)
    goals = trace['joint_trajectory'][:-1] + .03 * trace['actions'].astype(float)
    error = samples[:, 0] - np.repeat(goals, counts, axis=0)
    end_error = trace['joint_trajectory'][1:] - goals
    peaks = np.abs(samples[:, 1:]).max(axis=(0, 2))
    if not np.isfinite(samples).all():
        raise FloatingPointError('nonfinite reference')
    row.update(samples=len(samples), peak_velocity_rad_s=float(peaks[0]),
               peak_acceleration_rad_s2=float(peaks[1]), peak_jerk_rad_s3=float(peaks[2]),
               goal_rmse_rad=float(np.sqrt(np.mean(error ** 2))),
               end_goal_rmse_rad=float(np.sqrt(np.mean(end_error ** 2))),
               end_speed_rad_s=float(np.max(abs(samples[-1, 1]))),
               arrival_s=row['seconds'] if row['success'] else None)
    sid = row['scenario_id']
    if sid in TRACE_IDS:
        np.savez_compressed(folder / f'{sid}.npz', **trace, controller_q_v_a_j=samples,
                            goal_rad=goals, cycle_counts=counts,
                            time_s=(np.arange(len(samples))+1)*DT)
    save(folder / f'{sid}.json', row)
    return row


def run(group, workers, root, limit=None):
    verify()
    model = BASELINE if group in ('A', 'A_dense', 'B') else root / 'tune' / 'actor.pt'
    cases = records('validation')
    if len(cases) != 128 or any(r['scenario']['split'] != 'validation' for r in cases):
        raise ValueError('validation split changed')
    if limit:
        cases = cases[:limit]
    folder = root / group
    folder.mkdir(parents=True, exist_ok=True)
    spec = dict(group=group, model=sha(model), contract=sha(CONTRACT), dll=sha(DLL),
                validation=sha(V5/'data/validation.json'), n=len(cases), limits=list(LIMITS),
                noise=SENSOR if group == 'D' else {}, seed=767, control_hz=10, reference_hz=1000,
                sources={p.name:sha(p) for p in [Path(__file__), ROOT/'cr35_ruckig_env.py',
                        ROOT.parent/'cr35_runtime/policy_inference.py', ROOT/'cr35_env.py']})
    protocol = folder / 'protocol.json'
    if protocol.exists() and read(protocol) != spec:
        raise ValueError('changed run settings, choose a new --output')
    save(protocol, spec)
    started = time.perf_counter()
    pending = [r for r in cases if not (folder / f"{r['scenario']['scenario_id']}.json").exists()]
    if pending:
        with ProcessPoolExecutor(max_workers=workers, initializer=setup, initargs=(group, model)) as pool:
            futures = [pool.submit(evaluate, r, folder) for r in pending]
            for i, future in enumerate(as_completed(futures), len(cases) - len(pending) + 1):
                row = future.result()
                if i % 8 == 0 or i == len(cases):
                    print(group, i, '/', len(cases), 'elapsed_s', round(time.perf_counter()-started), flush=True)
    rows = [read(folder / f"{r['scenario']['scenario_id']}.json") for r in cases]
    if group == 'A':
        with (LONG/'validation/020000/episodes.csv').open(encoding='utf-8-sig') as file:
            original = {int(r['scenario_id']): r for r in csv.DictReader(file)}
        for r in rows:
            prior = original[r['scenario_id']]
            for key in ('success','collision_type','collision','timeout','steps'):
                if str(r[key]) != prior[key]:
                    raise ValueError(f"baseline mismatch {r['scenario_id']} {key}")
            for key in ('min_capsule_m','position_mm','orientation_deg'):
                if abs(float(prior[key])-r[key]) > 1e-6:
                    raise ValueError(f"baseline mismatch {r['scenario_id']} {key}")
    write_csv(folder/'episodes.csv', rows)
    from common import stats
    result = stats(rows)
    save(folder/'summary.json', result)
    print(group, {k:result['overall'][k] for k in ('n','successes','collisions','timeouts','errors')}, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('groups', nargs='+', choices=['A','A_dense','B','C','D'])
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--output', type=Path, default=OUT)
    parser.add_argument('--limit', type=int, choices=range(1,129))
    args = parser.parse_args()
    for group in args.groups:
        run(group, args.workers, args.output.resolve(), args.limit)
