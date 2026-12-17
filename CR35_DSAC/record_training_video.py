"""Record one CR35 DSAC-policy rollout as an MP4 video.

The script uses PyBullet's offscreen camera, so it works without opening a GUI
window. It loads the selected DSAC checkpoint, records the full workcell scene,
and writes a short JSON sidecar describing the checkpoint and episode result.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import pybullet as p
import torch

ROOT = Path(__file__).resolve().parent
DSAC_ROOT = Path(r"D:\code\DSAC-v2")
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(DSAC_ROOT))

from cr35_env import make_cr35_env
from DSAC_train import build_algorithm, build_contract, load_config


def parse_args():
    parser = argparse.ArgumentParser(description="Record one CR35 DSAC rollout")
    parser.add_argument(
        "--checkpoint",
        default=str(ROOT / "runs" / "gui_scene_smoke" / "checkpoint_final.pt"),
    )
    parser.add_argument("--config", help="Defaults to the checkpoint's saved environment configuration")
    parser.add_argument("--output", default=str(ROOT / "videos" / "cr35_rollout.mp4"))
    parser.add_argument("--seed", type=int, default=91)
    parser.add_argument("--fps", type=int, default=10)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--deterministic", action="store_true")
    return parser.parse_args()


def render_frame(env, width, height):
    """Render a fixed oblique view containing the robot and training scene."""
    view = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=[0.85, -0.18, 0.85],
        distance=5.1,
        yaw=38,
        pitch=-20,
        roll=0,
        upAxisIndex=2,
        physicsClientId=env.client,
    )
    projection = p.computeProjectionMatrixFOV(
        fov=55,
        aspect=width / height,
        nearVal=0.1,
        farVal=15.0,
    )
    image = p.getCameraImage(
        width,
        height,
        viewMatrix=view,
        projectionMatrix=projection,
        renderer=p.ER_TINY_RENDERER,
        physicsClientId=env.client,
    )
    rgba = np.asarray(image[2], dtype=np.uint8).reshape(height, width, 4)
    return rgba[:, :, :3]


def add_goal_marker(env):
    """Draw the target origin and a segment along its local +Z axis."""
    color = [0.0, 0.90, 1.0, 1.0]
    length = 0.25
    # TinyRenderer captures visual bodies in DIRECT mode. The marker has no
    # collision geometry, so it does not affect the rollout.
    origin_shape = p.createVisualShape(
        p.GEOM_SPHERE, radius=0.029, rgbaColor=color, physicsClientId=env.client)
    segment_shape = p.createVisualShape(
        p.GEOM_CYLINDER, radius=0.012, length=length, rgbaColor=color,
        visualFramePosition=[0.0, 0.0, length / 2.0], physicsClientId=env.client)
    markers = []
    for shape in (origin_shape, segment_shape):
        markers.append(p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=-1, baseVisualShapeIndex=shape,
            basePosition=env.goal_position.tolist(), baseOrientation=env.goal_orientation,
            physicsClientId=env.client))
    return markers


def main():
    args = parse_args()
    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"DSAC checkpoint does not exist: {checkpoint}")

    saved_config = checkpoint.with_name("environment_config.yaml")
    config = load_config(args.config or (saved_config if saved_config.exists() else ROOT / "config.yaml"))
    env = make_cr35_env(config=config, render=False, seed=args.seed)
    # Apply recording-only colors so the CAD surfaces remain distinguishable
    # in TinyRenderer, whose default URDF material output is nearly white.
    for link in range(-1, p.getNumJoints(env.robot_id, physicsClientId=env.client)):
        p.changeVisualShape(env.robot_id, link, rgbaColor=[0.16, 0.30, 0.48, 1.0],
                            physicsClientId=env.client)
    for link in range(-1, p.getNumJoints(env.human_id, physicsClientId=env.client)):
        p.changeVisualShape(env.human_id, link, rgbaColor=[1.0, 0.08, 0.04, 1.0],
                            physicsClientId=env.client)
    if "cr45" in env.scene_ids:
        for link in range(-1, p.getNumJoints(env.scene_ids["cr45"], physicsClientId=env.client)):
            p.changeVisualShape(env.scene_ids["cr45"], link, rgbaColor=[0.36, 0.40, 0.45, 1.0],
                                physicsClientId=env.client)
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    contract = build_contract(env, "video")
    saved_contract = checkpoint.with_name("policy_contract.json")
    if saved_contract.exists():
        expected = json.loads(saved_contract.read_text(encoding="utf-8"))
        for key in ("action_mode", "action_dimension", "observation_dimension", "capsule_distance"):
            if expected.get(key) != contract.get(key):
                env.close()
                raise ValueError(f"Recording configuration differs from checkpoint for {key}")
    algorithm = build_algorithm(torch, env.observation_space.shape[0], contract)
    state_dict = torch.load(checkpoint, map_location="cpu")
    algorithm.networks.load_state_dict(state_dict)
    algorithm.networks.eval()

    episode_return = 0.0
    recorded_steps = 0
    observation, _ = env.reset(seed=args.seed)
    add_goal_marker(env)
    video = imageio.get_writer(
        str(output), fps=args.fps, codec="libx264", quality=8,
        macro_block_size=None,
    )
    try:
        video.append_data(render_frame(env, args.width, args.height))
        for _ in range(env.max_episode_steps):
            state = torch.as_tensor(observation, dtype=torch.float32).unsqueeze(0)
            with torch.no_grad():
                logits = algorithm.networks.policy(state)
                distribution = algorithm.networks.create_action_distributions(logits)
                if args.deterministic:
                    action = distribution.mode()
                else:
                    action, _ = distribution.sample()
            action = action[0].cpu().numpy().astype(np.float32)
            observation, reward, terminated, truncated, info = env.step(action)
            episode_return += float(reward)
            recorded_steps += 1
            video.append_data(render_frame(env, args.width, args.height))
            if terminated or truncated:
                break
    finally:
        video.close()
        env.close()

    metadata = {
        "checkpoint": str(checkpoint),
        "seed": args.seed,
        "deterministic": args.deterministic,
        "goal_hole": int(env.goal_hole),
        "recorded_steps": recorded_steps,
        "episode_return": episode_return,
        "success": bool(info.get("success", False)),
        "collision": bool(info.get("collision", False)),
        "final_position_error_m": info.get("position_error_m"),
        "final_orientation_error_deg": info.get("orientation_error_deg"),
        "final_min_clearance_m": info.get("d_min_m"),
        "action_mode": contract["action_mode"],
        "distance_feature": "capsule_gap" if env.capsule_config is not None else "point_distance",
    }
    sidecar = output.with_suffix(".json")
    sidecar.write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({"video": str(output), **metadata}, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
