"""Train and select simulator-only reference timing policies with the local DSAC-V2 learner."""
import argparse
import json
import math
import os
import random
import shutil
import subprocess
import sys
import traceback
from pathlib import Path

import numpy as np

from DSAC_train import Replay, build_algorithm, build_contract, _load_torch
from freeze_dynamic import RUN, read, save, digest
from timing_env import Timing, load_split, rule

SETTINGS = dict(batch=128, learn_after=256, bc_steps=4000, bc_weight=60.0,
                alpha=0.02, log_std=-1.7, reward_scale=0.02, mode_threshold=0.35,
                actor_lr=0.00003, critic_lr=0.0003, hidden=[256]*3,
                gamma=0.99, tau=0.005, delay_update=2, preview_seconds=1.0,
                imitation_temperature=0.2, teacher_action_weights={-1: 2.0, 0: 3.0, 1: 1.0})


def contract_for(sim, seed):
    c = build_contract(sim.env, f"timing_dsac_{seed}")
    c.update(action_dimension=1, action_mode="reference_timing_only",
             action_low=[-1.], action_high=[1.], observation_dimension=82,
             reference_residual_scale_rad=0., old_47x6_compatible=False,
             observation_layout="q6_dq6_pose_error6_keypoints21_point_clearance1_zero_residual6_progress1_"
                                "keypoint_diff21_last_gate1_remaining1_forecast_contact6_forecast_point_distance6",
             human_velocity_estimator="backward difference from two 10Hz samples, divided by 2.5 m/s",
             preview="Known simulated motion only. Fwd edges 1..4, hold, reverse. Six samples per 100 ms.",
             decoder="a < -0.35: reverse, a > 0.35: advance, otherwise wait. Clamp at endpoints.",
             joint_increment_limit_rad=sim.env.action_scale.tolist(),
             reference_counts=sim.counts, start_rad=sim.env.initial_joints.tolist(),
             reference_goals_rad={h: q.tolist() for h, q in sim.env.reference_goals.items()},
             training=SETTINGS, decision_hz=10, geometry_hz=60,
             policy_method="DSAC-V2 with balanced weighted offline teacher regularization",
             simulator_collision_lookahead_only=True)
    if sim.horizon:
        c["observation_dimension"] = 82 + 2 * (sim.preview_ticks - 4) + 3
        c["observation_layout"] += f"_long_preview_{sim.preview_ticks}_feasible_continuation3"
        c["training"] = dict(SETTINGS, preview_seconds=sim.horizon / sim.env.control_hz)
        c["preview"] += (" Continuation flags for advance, hold, reverse via time search "
                         f"over {sim.horizon} ticks. Teacher: independent offline time search.")
    return c


def make_model(torch, contract):
    alg = build_algorithm(torch, contract["observation_dimension"], contract, baseline=True)
    alg.bc_regularization_weight = SETTINGS["bc_weight"]
    return alg


def decide(value):
    if not math.isfinite(value):
        raise FloatingPointError("Policy produced a non-finite action")
    threshold = SETTINGS["mode_threshold"]
    return int(value > threshold) - int(value < -threshold)


def policy_value(torch, actor, obs, sample):
    with torch.no_grad():
        logits = actor.policy(torch.from_numpy(obs)[None])
        dist = actor.create_action_distributions(logits)
        return float((dist.sample()[0] if sample else dist.mode()).item())


def evaluate_one(sim, scenario, mode, actor, torch):
    trace = []
    event = "exception"
    error = None
    initialized = False
    try:
        sim.reset(scenario)
        initialized = True
        if sim.start_collision:
            event = "initial_contact"
        else:
            for _ in range(sim.env.max_episode_steps):
                if mode == "zero":
                    value = 1.
                elif mode == "wait":
                    value = float(rule(sim.look()))
                elif mode == "dsac":
                    value = policy_value(torch, actor, sim.observation(), False)
                else:
                    raise ValueError(mode)
                gate = decide(value)
                event, _ = sim.step(gate)
                trace.append([sim.t, value, gate, sim.last, sim.k, sim.d])
                if event:
                    break
    except Exception:
        event = "exception"
        error = traceback.format_exc()
    success = event == "success" and sim.t <= 160 and sim.error[0] <= .003 and sim.error[1] <= 2.
    return dict(scenario_id=scenario["scenario_id"], hole=scenario["hole"], mode=mode,
                outcome=event, success=bool(success), collision=event in ("arm_human","link7_human","initial_contact"),
                timeout=event=="timeout", exception=error, steps=len(trace),
                final_position_mm=1000*sim.error[0] if initialized else None,
                final_orientation_deg=sim.error[1] if initialized else None,
                min_keypoint_m=sim.minimum if initialized else None,
                holds=sum(x[3]==0 for x in trace), reversals=sum(x[3]<0 for x in trace),
                first_nonforward=next((x[0] for x in trace if x[3]<=0), None),
                resume_count=sum(a[3]<=0 and b[3]>0 for a,b in zip(trace,trace[1:])), trace=trace)


def summarize(rows):
    n = len(rows)
    count = sum(x["success"] for x in rows)
    rate = count / n
    z = 1.95996398454
    center = (count + z*z/2)/(n+z*z)
    half = z * math.sqrt(n*rate*(1-rate) + z*z/4)/(n+z*z)
    result = dict(n=n, successes=count, rate=rate, wilson95=[max(0,center-half),min(1,center+half)],
                  collisions=sum(x["collision"] for x in rows), timeouts=sum(x["timeout"] for x in rows),
                  exceptions=sum(bool(x["exception"]) for x in rows))
    for name in ("steps","holds","reversals","final_position_mm","final_orientation_deg","min_keypoint_m"):
        values = [x[name] for x in rows if x[name] is not None]
        if values:
            result[name] = dict(mean=float(np.mean(values)), min=min(values), max=max(values))
    return result


def stable(history):
    if len(history) < 3:
        return False
    window = history[-3:]
    return (all(x["finite"] and x["rate"] >= .95 and not x["collisions"] and not x["exceptions"]
                for x in window)
            and np.ptp([x["rate"] for x in window]) <= .0200000001)


def rank(row):
    return (row["rate"], -row["collisions"], -row["steps"]["mean"], row["step"], -row["seed"])


def atomic_pt(torch, value, path):
    tmp = path.with_suffix(".tmp")
    torch.save(value, tmp)
    tmp.replace(path)


def assert_finite(torch, net):
    if not all(torch.isfinite(t).all().item() for t in net.state_dict().values()):
        raise FloatingPointError("Nonfinite network")


def fit(seed, out, protocol):
    out.mkdir(parents=True, exist_ok=True)
    torch = _load_torch()
    from torch.utils.tensorboard import SummaryWriter
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    random.seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)
    train, val = load_split("train"), load_split("validation")
    sim = Timing()
    c = contract_for(sim, seed)
    save(out / "contract.json", c)
    alg = make_model(torch, c)
    net = alg.networks
    optimizers = [net.policy_optimizer, net.q1_optimizer, net.q2_optimizer]
    data = np.load(RUN / "teacher.npz")
    states = torch.from_numpy(data["obs"])
    labels = torch.tensor(data["gate"][:,None],dtype=torch.float32)*.8
    # Balance rare braking and reversing examples from training scenarios only.
    groups = [torch.where(labels[:,0].sign() == g)[0] for g in (-1,0,1)]
    sample_weights = torch.tensor([SETTINGS["teacher_action_weights"][int(v)]
                                   for v in np.sign(data["gate"])], dtype=torch.float32)

    def demonstrations():
        ids = torch.cat([group[torch.multinomial(sample_weights[group],128,replacement=True)]
                         for group in groups])
        return states[ids], labels[ids]

    replay = Replay(protocol["max_steps"], c["observation_dimension"], 1, seed)
    history, episodes = [], []
    step = 0
    order = rng.permutation(len(train))
    scene_index = int(order[0])
    sim.reset(train[scene_index])
    obs = sim.observation()
    resume = out / "resume.pt"
    if resume.exists():
        state = torch.load(resume, map_location="cpu", weights_only=False)
        assert state["protocol"] == digest(RUN/"protocol.json") and state["contract"] == digest(out/"contract.json")
        net.load_state_dict(state["net"])
        for opt, values in zip(optimizers,state["optimizers"]):
            opt.load_state_dict(values)
        step, history, episodes, order = (state[k] for k in ("step","history","episodes","order"))
        alg.mean_std1, alg.mean_std2 = state["running_std"]
        replay = state["replay"]
        scene_index = int(order[len(episodes)%len(train)])
        sim.reset(train[scene_index])
        for move in state["moves"]:
            sim.step(move)
        obs = sim.observation()
        np.testing.assert_allclose(obs,state["obs"],atol=1e-6)
        rng.bit_generator.state = state["rng"]
        torch.set_rng_state(state["torch_rng"])
        print("Recovered step",step,flush=True)
    writer = SummaryWriter(str(out/"tensorboard"),purge_step=step+1 if step else None,flush_secs=15)

    def snapshot():
        assert_finite(torch,net)
        atomic_pt(torch,dict(step=step, history=history, episodes=episodes, order=order,
                             protocol=digest(RUN/"protocol.json"), contract=digest(out/"contract.json"),
                             net=net.state_dict(), optimizers=[opt.state_dict() for opt in optimizers],
                             running_std=(alg.mean_std1,alg.mean_std2), replay=replay, moves=sim.steps,
                             obs=obs, rng=rng.bit_generator.state,torch_rng=torch.get_rng_state()),resume)
        save(out/"episodes.json",episodes)
        save(out/"validation_history.json",history)
        writer.flush()

    def validate():
        # Restore the complete training episode, including the previous movement.
        saved_state = sim.state()
        net.eval()
        rows = [evaluate_one(sim,s,"dsac",net,torch) for s in val]
        net.train()
        sim.restore(saved_state)
        restored = sim.observation()
        if not np.allclose(obs, restored, atol=1e-6):
            difference = float(np.max(np.abs(obs - restored)))
            raise RuntimeError(f"Failed to restore training timing state exactly, max observation error {difference}")
        assert_finite(torch,net)
        summary = dict(step=step,seed=seed,finite=True,**summarize(rows))
        save(out/f"validation_{step}.json",rows)
        atomic_pt(torch,net.state_dict(),out/f"checkpoint_{step}.pt")
        for key in ("rate","collisions","timeouts","exceptions"):
            writer.add_scalar("validation/"+key,summary[key],step)
        print("Validation",step,summary["successes"],"/",len(rows),"collisions",summary["collisions"],
              "errors",summary["exceptions"],flush=True)
        return summary

    try:
        if not step:
            net.policy_optimizer.param_groups[0]["lr"] = .0005
            for i in range(SETTINGS["bc_steps"]):
                x,y = demonstrations()
                pred = net.create_action_distributions(net.policy(x)).mode()
                loss = (pred-y).square().mean()
                if not torch.isfinite(loss):
                    raise FloatingPointError("Non-finite demonstration loss")
                net.policy_optimizer.zero_grad()
                loss.backward()
                net.policy_optimizer.step()
            net.policy_optimizer.param_groups[0]["lr"] = SETTINGS["actor_lr"]
            with torch.no_grad():
                net.policy.log_std.fill_(SETTINGS["log_std"])
                net.policy_target.load_state_dict(net.policy.state_dict())
            eval_actor = make_model(torch, c)
            eval_actor.networks.policy.load_state_dict(net.policy.state_dict())
            eval_actor.networks.eval()
            initial = [evaluate_one(sim,s,"dsac",eval_actor.networks,torch) for s in val]
            initial_summary = dict(step=0,seed=seed,finite=True,**summarize(initial))
            history.append(initial_summary)
            save(out/"validation_imitation.json",initial)
            writer.add_scalar("validation/rate",initial_summary["rate"],0)
            print("Teacher validation",seed,initial_summary["successes"],"/",len(initial),
                  "collisions",initial_summary["collisions"],flush=True)
            print("Teacher initialized",seed,float(loss.detach()),flush=True)
            validate()
        while step < protocol["max_steps"] and not stable(history):
            step += 1
            action = policy_value(torch,net,obs,True)
            outcome, terms = sim.step(decide(action))
            nxt = np.zeros_like(obs) if outcome else sim.observation()
            if not np.isfinite(list(terms.values())).all():
                raise FloatingPointError("Nonfinite transition")
            replay.add(obs,[action],terms["total"]*SETTINGS["reward_scale"],nxt,bool(outcome))
            obs = nxt
            for key,value in terms.items():
                writer.add_scalar("reward/"+key,value,step)
            if step >= SETTINGS["learn_after"]:
                batch = replay.sample(SETTINGS["batch"],torch)
                batch["bc_obs"],batch["bc_act"] = demonstrations()
                metrics = alg.local_update(batch,step)
                for key,value in metrics.items():
                    if not math.isfinite(float(value)):
                        raise FloatingPointError(f"Nonfinite {key} at {step}")
                    if step % 100 == 0:
                        writer.add_scalar(key,float(value),step)
            if outcome:
                scene = train[scene_index]
                episodes.append(dict(step=step,scenario_id=scene["scenario_id"],hole=sim.hole,steps=sim.t,
                                     outcome=outcome,episode_return=sim.reward,minimum_m=sim.minimum,
                                     error_mm=1000*sim.error[0],angle_deg=sim.error[1],moves=sim.steps))
                writer.add_scalar("episode/return",sim.reward,step)
                writer.add_scalar("episode/success",float(outcome=="success"),step)
                writer.add_scalar("episode/collision",float(outcome.endswith("_human")),step)
                if len(episodes)%len(train) == 0:
                    order = rng.permutation(len(train))
                scene_index = int(order[len(episodes)%len(train)])
                sim.reset(train[scene_index])
                obs = sim.observation()
            if step % 500 == 0:
                print("Training",seed,step,"episodes",len(episodes),flush=True)
            if step % protocol["validation_interval"] == 0:
                history.append(validate())
            if step % 1000 == 0:
                snapshot()
        candidates = history[-3:] if stable(history) else history
        best = max(candidates,key=rank)
        result = dict(seed=seed, step=step, episodes=len(episodes), best=best, converged=bool(stable(history)),
                      updates=step-SETTINGS["learn_after"]+1)
        save(out/"result.json",result)
        print("Done",result,flush=True)
    finally:
        writer.close()
        sim.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--eval-interval", type=int)
    args = parser.parse_args()
    protocol = read(RUN/"protocol.json")
    if args.seed is not None:
        if args.max_steps is not None:
            protocol["max_steps"] = args.max_steps
        if args.eval_interval is not None:
            protocol["validation_interval"] = args.eval_interval
        fit(args.seed, RUN/f"seed_{args.seed}", protocol)
        return
    if (RUN/"selection.json").exists():
        raise RuntimeError("Selection already locked")
    for split in protocol["manifests"]:
        scenes = load_split(split)
        records = read(RUN/f"preflight_{split}.json")
        assert [r["id"] for r in records] == [s["scenario_id"] for s in scenes]
        assert all(r["plan"] and len(r["plan"]) <= 160 for r in records)
    children = []
    for seed in protocol["seeds"]:
        out = RUN/f"seed_{seed}"
        out.mkdir(exist_ok=True)
        if (out/"result.json").exists():
            continue
        with (out/"stdout.log").open("a") as log, (out/"stderr.log").open("a") as err:
            child = subprocess.Popen([sys.executable, "-X","faulthandler","-u",__file__,"--seed",str(seed)],
                                     stdout=log, stderr=err, creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        children.append((out,child))
        print(seed,child.pid,flush=True)
    failed = []
    for out,child in children:
        code = child.wait()
        (out/"exit_code.txt").write_text(str(code),encoding="ascii")
        if code:
            failed.append(out.name)
    if failed:
        raise RuntimeError("Training failed: "+str(failed))
    results = [read(RUN/f"seed_{s}"/"result.json") for s in protocol["seeds"]]
    selected = max(results,key=lambda x:(x["converged"],*rank(x["best"])))
    out = RUN/f"seed_{selected['seed']}"
    model = out/f"checkpoint_{selected['best']['step']}.pt"
    shutil.copy2(model,RUN/"selected.pt")
    shutil.copy2(out/"contract.json",RUN/"policy_contract.json")
    save(RUN/"selection.json",dict(results=results,selected=selected,
                                  protocol=digest(RUN/"protocol.json"),sha256=digest(model)))
    print("Selected",selected,flush=True)


if __name__ == "__main__":
    main()
