"""Replay the three saved hole1 cases and plot their measured trajectories."""

from pathlib import Path

import imageio.v2 as imageio
import matplotlib
import numpy as np
import pybullet as p
from PIL import Image, ImageDraw, ImageFont
import torch

from cr35_env import make_cr35_env
from DSAC_train import build_algorithm, build_contract, load_config
from record_training_video import add_goal_marker

matplotlib.use("Agg")
from matplotlib import pyplot as plt


ROOT = Path(__file__).resolve().parent
RUN = ROOT / "runs" / "residual_3mm_seed100"
OUT = RUN / "visualization"
WIDTH, HEIGHT = 600, 450
COLORS = ("#c54a36", "#c37718", "#a3356b")
KEYPOINTS = ("Head", "L shoulder", "R shoulder", "L elbow", "R elbow", "L hand", "R hand")


def render(env, case, info):
    client = env.client
    view = p.computeViewMatrixFromYawPitchRoll([0.88, 0.48, 1.13], 3.65, 49, -24, 0, 2)
    projection = p.computeProjectionMatrixFOV(44, WIDTH / HEIGHT, 0.07, 10)
    camera = p.getCameraImage(WIDTH, HEIGHT, view, projection,
                              renderer=p.ER_TINY_RENDERER, physicsClientId=client)
    pixels = np.asarray(camera[2], dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)
    frame = Image.fromarray(pixels).convert("RGB")
    draw = ImageDraw.Draw(frame)
    body = ImageFont.truetype("C:/Windows/Fonts/segoeui.ttf", 18)
    title = ImageFont.truetype("C:/Windows/Fonts/segoeuib.ttf", 24)
    profile = env.config["baseline_human_profiles"][case]
    draw.rectangle((0, 0, WIDTH, 66), fill="#172332")
    draw.text((16, 7), f"Human profile {case + 1}  |  Hole 1", font=title, fill="white")
    draw.text((16, 38), f"Base {profile['base_m']} m   |   Yaw {profile['yaw_deg']} deg",
              font=body, fill="#d4e0ec")
    draw.rectangle((0, HEIGHT - 37, WIDTH, HEIGHT), fill="#172332")
    distance = env.last_clearance
    status = "Reached" if info.get("success") else "Replay"
    draw.text((16, HEIGHT - 30), f"{env.step_count / env.control_hz:4.1f} s   |   "
              f"Keypoint distance {distance:.3f} m   |   {status}", font=body, fill="white")
    return frame


def capture(env, actor, case, frames):
    obs, _ = env.reset(options={"hole": 1, "human_profile": case})
    markers = add_goal_marker(env)
    base_positions, keypoints, tool = [], [], []
    info = {}
    while True:
        base_positions.append(p.getBasePositionAndOrientation(
            env.human_id, physicsClientId=env.client)[0])
        keypoints.append(env._human_keypoints())
        tool.append(env._robot_pose()[0])
        frames.append(render(env, case, info))
        if info.get("success"):
            break
        with torch.no_grad():
            logits = actor.policy(torch.from_numpy(obs)[None])
            action = actor.create_action_distributions(logits).mode()[0].numpy()
        obs, _, terminated, truncated, info = env.step(action)
        if (terminated or truncated) and not info["success"]:
            raise RuntimeError(f"Profile {case + 1} failed during replay: {info}")
    # The two goal markers are visual-only bodies. Remove them before reset.
    for body in markers:
        p.removeBody(body, physicsClientId=env.client)
    print(f"Profile {case + 1}: {env.step_count} steps, "
          f"{info['position_error_m'] * 1000:.3f} mm", flush=True)
    return np.asarray(base_positions), np.asarray(keypoints), np.asarray(tool)


def plot_trajectories(traces, start, target):
    fig, (plan, trend) = plt.subplots(1, 2, figsize=(12, 5.2), layout="constrained")
    for case, (base, points, tool) in enumerate(traces):
        color = COLORS[case]
        plan.plot(base[:, 0], base[:, 1], color=color, linewidth=5, solid_capstyle="round",
                  label=f"Human {case + 1} base")
        for hand in (5, 6):
            plan.plot(points[:, hand, 0], points[:, hand, 1], color=color, linewidth=1, alpha=0.6)
        plan.plot(tool[:, 0], tool[:, 1], color="#174970", linewidth=1.5, alpha=0.85,
                  label="Tool paths (3 replays)" if case == 0 else None)
        times = np.arange(len(base)) / 10
        trend.plot(times, base[:, 0], color=color, linewidth=2, label=f"Human {case + 1} base X")
    plan.scatter([start[0]], [start[1]], marker="o", color="#174970", zorder=5, label="Tool start")
    plan.scatter([target[0]], [target[1]], marker="*", s=140, color="#00888b", zorder=5, label="Hole 1 target")
    plan.set_aspect("equal", adjustable="datalim")
    plan.set(title="Top view  |  thin colored lines show both hands", xlabel="World X (m)", ylabel="World Y (m)")
    trend.set(title="Human base sways along world X", xlabel="Replay time (s)", ylabel="World X (m)")
    for axis in (plan, trend):
        axis.grid(alpha=0.2)
        axis.legend(fontsize=9, loc="best")
    fig.savefig(OUT / "human_trajectories.png", dpi=170)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    env = make_cr35_env(load_config(RUN / "environment_config.yaml"), seed=100)
    try:
        algorithm = build_algorithm(torch, 47, build_contract(env, "replay"), baseline=True)
        algorithm.networks.load_state_dict(torch.load(
            RUN / "checkpoint_final.pt", weights_only=True, map_location="cpu"))
        algorithm.networks.eval()
        for body, color in ((env.robot_id, [0.1, 0.35, 0.66, 1]),
                            (env.human_id, [0.95, 0.32, 0.13, 1])):
            for link in range(-1, p.getNumJoints(body, physicsClientId=env.client)):
                p.changeVisualShape(body, link, rgbaColor=color, physicsClientId=env.client)
        recordings = [[], [], []]
        traces = [capture(env, algorithm.networks, case, recordings[case]) for case in range(3)]
        plot_trajectories(traces, traces[0][2][0], env.goal_position)
        with imageio.get_writer(OUT / "human_motion_replay.mp4", fps=10, codec="libx264",
                                pixelformat="yuv420p", macro_block_size=None,
                                output_params=["-movflags", "+faststart"]) as video:
            for index in range(max(map(len, recordings)) + 12):
                panel = Image.new("RGB", (3 * WIDTH, HEIGHT))
                for case, frames in enumerate(recordings):
                    panel.paste(frames[min(index, len(frames) - 1)], (case * WIDTH, 0))
                video.append_data(np.asarray(panel))
    finally:
        env.close()


if __name__ == "__main__":
    main()
