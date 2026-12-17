"""Record ten deterministic replays from the completed V3 formal test ledger."""

from pathlib import Path
import json

import imageio.v2 as imageio
import numpy as np
import pybullet as p
import torch
from PIL import Image, ImageDraw, ImageFont

from dynamic_train import SETTINGS, assert_finite, evaluate_one, make_model
from freeze_dynamic import RUN, digest, read
from timing_env import Timing, load_split


SUCCESS_COUNT_PER_HOLE = 4


def configure_visuals(sim):
    env = sim.env
    for link in range(-1, p.getNumJoints(env.robot_id, physicsClientId=env.client)):
        p.changeVisualShape(env.robot_id, link, rgbaColor=[0.12, 0.32, 0.58, 1], physicsClientId=env.client)
    for link in range(-1, p.getNumJoints(env.human_id, physicsClientId=env.client)):
        p.changeVisualShape(env.human_id, link, rgbaColor=[0.92, 0.20, 0.12, 1], physicsClientId=env.client)


def camera_frame(sim, case_id, step, status, hole, distance):
    client = sim.env.client
    view = p.computeViewMatrixFromYawPitchRoll(
        [0.85, 0.55, 0.88], 4.2, 47, -25, 0, 2, physicsClientId=client)
    projection = p.computeProjectionMatrixFOV(50, 16/9, 0.08, 12)
    image = p.getCameraImage(1280, 720, view, projection,
                             renderer=p.ER_TINY_RENDERER, physicsClientId=client)
    frame = Image.fromarray(np.asarray(image[2], dtype=np.uint8).reshape(720,1280,4)[:,:,:3])
    draw = ImageDraw.Draw(frame)
    title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 23)
    text = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 19)
    draw.rectangle((0,0,1280,72), fill=(18,30,45))
    draw.text((20,8), f"Formal test replay {case_id} | Hole {hole}", font=title, fill="white")
    draw.text((20,42), f"t={step/10:.1f}s   gate={sim.last:+d}   keypoint clearance={distance:.3f}m",
              font=text, fill=(218,231,243))
    draw.rectangle((0,678,1280,720), fill=(18,30,45))
    draw.text((20,686), status, font=text, fill=(255,220,150) if status != "SUCCESS" else (160,245,190))
    return np.asarray(frame)


def main():
    ledger = [json.loads(line) for line in (RUN/"test_episodes.jsonl").read_text().splitlines()]
    dsac = {row["scenario_id"]: row for row in ledger if row["mode"] == "dsac"}
    scenarios = load_split("test")
    failed = [row for row in dsac.values() if not row["success"]]
    selected = []
    for hole in (1,2):
        successes = [row for row in dsac.values() if row["hole"] == hole and row["success"]]
        selected.extend(sorted(successes,key=lambda x:x["scenario_id"])[:SUCCESS_COUNT_PER_HOLE])
    # Add held-out failures to show the collision behavior faithfully, then
    # fill any remaining clip slots with distinct successes from either hole.
    selected.extend(sorted(failed,key=lambda x:x["scenario_id"]))
    selected_ids = {row["scenario_id"] for row in selected}
    remaining = [row for row in dsac.values()
                 if row["success"] and row["scenario_id"] not in selected_ids]
    for row in sorted(remaining,key=lambda x:(x["scenario_id"] % 2,x["scenario_id"])):
        if len(selected) == 10:
            break
        selected.append(row)
    if len(selected) != 10:
        raise RuntimeError(f"Expected ten replays, found {len(selected)}")

    torch.set_num_threads(1)
    sim = Timing()
    try:
        selection = read(RUN/"selection.json")
        contract = read(RUN/"policy_contract.json")
        if selection["sha256"] != digest(RUN/"selected.pt"):
            raise RuntimeError("The formal checkpoint hash has changed")
        if (contract["action_mode"] != "reference_timing_only"
                or contract["action_dimension"] != 1
                or contract["observation_dimension"] != 85
                or contract["training"] != SETTINGS):
            raise RuntimeError("The selected checkpoint is not the frozen V3 formal-test policy")
        model = make_model(torch,contract)
        model.networks.load_state_dict(torch.load(RUN/"selected.pt",map_location="cpu",weights_only=True),strict=True)
        model.networks.eval()
        assert_finite(torch,model.networks)
        configure_visuals(sim)
        scenario_map = {row["scenario_id"]:row for row in scenarios}
        output = RUN/"video"
        output.mkdir(exist_ok=True)
        mp4 = output/"best_formal_test_10_episodes.mp4"
        results, episode_summaries = [], []
        with imageio.get_writer(mp4,fps=10,codec="libx264",pixelformat="yuv420p",
                                macro_block_size=None,output_params=["-movflags","+faststart"]) as writer:
            for clip_number, ledger_row in enumerate(selected,1):
                scenario = scenario_map[ledger_row["scenario_id"]]
                sim.reset(scenario)
                status = "COLLISION AT RESET" if sim.start_collision else "RUNNING"
                writer.append_data(camera_frame(sim,ledger_row["scenario_id"],0,status,
                                                scenario["hole"],sim.minimum))
                if sim.start_collision:
                    raise RuntimeError(f"Frozen scenario starts in collision {scenario['scenario_id']}")
                for step in range(sim.env.max_episode_steps):
                    obs = sim.observation()
                    with torch.no_grad():
                        value = float(model.networks.create_action_distributions(
                            model.networks.policy(torch.from_numpy(obs)[None])).mode()[0].item())
                    gate = 1 if value > 0.35 else -1 if value < -0.35 else 0
                    outcome,_ = sim.step(gate)
                    status = outcome.upper() if outcome else "RUNNING"
                    writer.append_data(camera_frame(sim,ledger_row["scenario_id"],sim.t,status,
                                                    scenario["hole"],sim.minimum))
                    if outcome:
                        break
                actual = dict(clip=clip_number,scenario_id=scenario["scenario_id"],hole=scenario["hole"],
                              outcome=outcome,success=outcome=="success",collision=sim.env._is_collision(),
                              steps=sim.t,position_error_mm=1000*sim.error[0],
                              orientation_error_deg=sim.error[1],minimum_keypoint_distance_m=sim.minimum,
                              holds=sum(g==0 for g in sim.steps),reversals=sum(g<0 for g in sim.steps),
                              expected_test_outcome=ledger_row["outcome"])
                results.append(actual)
                episode_summaries.append(actual)
                writer.append_data(camera_frame(sim,scenario["scenario_id"],sim.t,
                                                "END - "+outcome.upper(),scenario["hole"],sim.minimum))
                print(f"Recorded {clip_number}/10 {scenario['scenario_id']} {outcome}",flush=True)
        (output/"best_formal_test_10_episodes.json").write_text(
            json.dumps({"checkpoint":str(RUN/"selected.pt"),"checkpoint_sha256":selection["sha256"],
                        "seed":selection["selected"]["seed"],"clips":results},
                       indent=2,ensure_ascii=False),encoding="utf-8")
        print("VIDEO",mp4,"SIZE",mp4.stat().st_size,flush=True)
    finally:
        sim.close()


if __name__=="__main__":
    main()
