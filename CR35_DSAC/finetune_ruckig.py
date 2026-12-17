"""Fine-tune the 20k actor on fresh Ruckig transitions from the training partition."""
import argparse
from copy import deepcopy
import json
import math
import time

from evaluate_ruckig import OUT, ROOT, BASELINE, CONTRACT, Policy, LIMITS, DLL, V5
from cr35_ruckig_env import RuckigEnv, records, verify, read, save, sha
from common import atomic_torch, check_finite
from DSAC_train import Replay
from feedback import build, packed
from schedule import actor_groups, configure, bound_head, settings
import numpy as np
import torch


def scenarios(seed):
    rng = np.random.default_rng(seed)
    train = [r['scenario'] for r in records('train')]
    if len(train) != 600 or any(s['split'] != 'train' for s in train):
        raise ValueError('unexpected training split')
    # Round-robin by hole and human motion, independently shuffled within each stratum.
    strata = {}
    for s in train:
        strata.setdefault((s['hole'], s['kind']), []).append(s)
    while True:
        for key in rng.permutation(len(strata)):
            pool = list(strata.values())[key]
            yield pool[rng.integers(len(pool))]


def train(root, steps, seed):
    verify()
    torch.set_num_threads(1)
    path = root / 'tune'
    path.mkdir(exist_ok=True, parents=True)
    if (path / 'settings.json').exists():
        raise FileExistsError('Use another output directory for a new trial')
    original = Policy()
    params = settings('balanced')
    params.update(capacity=steps, batch=64, expert_fraction=0., regularizer_anneal=steps)
    arch = original.model.mean.architecture
    alg = build(seed, arch)
    net = alg.networks
    net.policy.load_state_dict(original.model.state_dict())
    net.policy.train()
    net.policy_target.load_state_dict(net.policy.state_dict())
    with torch.no_grad():
        net.log_alpha.fill_(math.log(params['initial_alpha']))
    net.policy_optimizer = torch.optim.Adam(actor_groups(net.policy, params))
    net.alpha_optimizer.param_groups[0]['lr'] = params['alpha_lr']
    alg.target_entropy = params['target_entropy']
    alg.delay_update = params['actor_delay']
    alg.gamma = params['gamma']
    alg.tau = params['tau']
    teacher = deepcopy(original.model).eval().requires_grad_(False)
    buffer = Replay(steps, 95, 6, seed)
    stream = scenarios(seed)
    env = RuckigEnv(seed=seed)
    config = dict(seed=seed, steps=steps, algorithm='DSAC_V2', parent_sha256=sha(BASELINE),
                  dll=sha(DLL), params=params, limits=LIMITS, warmup=128,
                  train_sha256=sha(V5/'data/train.json'), source_sha256=sha(__file__),
                  critic_initialization='fresh', regularization='frozen parent policy',
                  rollout='10 Hz stochastic actor, C++ 1000 Hz, ideal tracking', simulation_only=True)
    save(path/'settings.json', config)
    updates = 0
    completed = 0
    ticks = 0
    metrics = {}
    started = time.monotonic()
    try:
        with (path/'episodes.jsonl').open('x', encoding='utf8') as log:
            done = True
            for step in range(1, steps+1):
                if done:
                    scene = next(stream)
                    obs, _ = env.reset(options={'scenario':scene})
                    if env._is_collision():
                        raise RuntimeError('initial contact in training scene')
                    episode_reward = 0.
                    gap = math.inf
                with torch.no_grad():
                    logits = net.policy(torch.from_numpy(obs)[None])
                    action = net.create_action_distributions(logits).sample()[0][0].numpy()
                new, reward, term, trunc, info = env.step(action)
                if not np.isfinite(new).all() or not math.isfinite(reward):
                    raise FloatingPointError('invalid joint transition')
                done = term or trunc
                ticks += info['sweep_samples']
                episode_reward += reward
                gap = min(gap, info['d_min_m'])
                buffer.add(obs, action, reward * params['reward_scale'], new, done)
                obs = new
                if step >= config['warmup'] and step % params['update_every'] == 0:
                    configure(alg, params, step)
                    batch = buffer.sample(params['batch'], torch)
                    with torch.no_grad():
                        batch['bc_obs'] = batch['obs']
                        batch['bc_act'] = teacher(batch['obs'])[:, :6].tanh()
                    updates += 1
                    metrics = {k:float(v) for k,v in alg.local_update(batch, updates).items()}
                    if updates % alg.delay_update == 0:
                        bound_head(net.policy, teacher, params)
                    if not all(map(math.isfinite, metrics.values())) or not check_finite(net):
                        raise FloatingPointError('nonfinite optimizer state')
                if done or step == steps:
                    completed += int(done)
                    log.write(json.dumps(dict(id=scene['scenario_id'], step=step, ticks=env.sample_count,
                              reward=episode_reward, success=info['success'], collision=info['collision_type'],
                              timeout=trunc, complete=done, min_gap_m=gap), allow_nan=False)+'\n')
                    log.flush()
                if step % 100 == 0 or step == steps:
                    status = dict(step=step, completed_episodes=completed, substeps=ticks,
                                  updates=updates, actor_updates=updates//alg.delay_update,
                                  elapsed_s=time.monotonic()-started, metrics=metrics)
                    save(path/'progress.json', status)
                    print(step, ticks, updates, completed, round(status['elapsed_s'], 2), flush=True)
                if step % 1000 == 0:
                    atomic_torch(path/f'actor_{step:06d}.pt', packed(net.policy))
        if updates < alg.delay_update:
            raise RuntimeError('insufficient training steps')
        net.policy.eval()
        with torch.inference_mode():
            probe = torch.from_numpy(buffer.obs[:buffer.size:5])
            change = (net.policy(probe)[:, :6].tanh()-teacher(probe)[:, :6].tanh()).abs()
        if not torch.isfinite(change).all() or change.max().item() == 0:
            raise RuntimeError('unchanged or invalid actor')
        atomic_torch(path/'actor.pt', packed(net.policy))
        contract = read(CONTRACT)
        contract.update(policy_id=f'cr35_ruckig_dsac_{steps}_{seed}', sim_hz=1000,
                        action='q_goal=q+0.03*a, 100 C++ Ruckig samples until contact or next decision',
                        actuator_lag='ideal tracking of jerk-limited reference')
        save(path/'actor.json', dict(**status, sha256=sha(path/'actor.pt'), parent_sha256=sha(BASELINE),
             contract=contract, training_action_mae=change.mean().item(), peak_change=change.max().item()))
        restored = Policy(path/'actor.pt')
        if not np.array_equal(restored(obs), net.policy(torch.from_numpy(obs)[None])[0,:6].tanh().detach().numpy()):
            raise RuntimeError('actor reload mismatch')
    finally:
        env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=type(OUT), default=OUT)
    parser.add_argument('--steps', type=int, default=5000)
    parser.add_argument('--seed', type=int, default=101)
    args = parser.parse_args()
    train(args.output, args.steps, args.seed)
