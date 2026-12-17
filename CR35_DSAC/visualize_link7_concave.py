"""Render the exact link7 concave collision mesh inside the CR35 workcell."""

from pathlib import Path

import numpy as np
import pybullet as p
import trimesh
from PIL import Image, ImageDraw
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

from cr35_env import make_cr35_env
from DSAC_train import load_config
from explore_cspace import START


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "cspace_results" / "link7_concave_visualization.png"


def render_view(env, target, distance, yaw, pitch, width, height, fov=50):
    """Render one camera view through PyBullet's offscreen TinyRenderer."""
    view = p.computeViewMatrixFromYawPitchRoll(
        cameraTargetPosition=target,
        distance=distance,
        yaw=yaw,
        pitch=pitch,
        roll=0,
        upAxisIndex=2,
        physicsClientId=env.client,
    )
    projection = p.computeProjectionMatrixFOV(
        fov=fov,
        aspect=width / height,
        nearVal=0.02,
        farVal=10.0,
    )
    result = p.getCameraImage(
        width,
        height,
        viewMatrix=view,
        projectionMatrix=projection,
        renderer=p.ER_TINY_RENDERER,
        physicsClientId=env.client,
    )
    rgba = np.asarray(result[2], dtype=np.uint8).reshape(height, width, 4)
    return Image.fromarray(rgba[:, :, :3], mode="RGB")


def main():
    config = load_config(ROOT / "config.yaml")
    env = make_cr35_env(config=config, render=False, seed=23)
    try:
        if env.link7_concave_id is None and env.tool_collision is None:
            raise RuntimeError("Enable link7_concave_collision in config.yaml first")

        env._set_robot_configuration(START)
        tool_state = p.getLinkState(
            env.robot_id, env.end_link, computeForwardKinematics=True,
            physicsClientId=env.client,
        )
        tool_position = list(tool_state[4])
        tool_orientation = list(tool_state[5])
        # Give the robot a contrasting material and hide the coincident CAD
        # visual of link7 to avoid z-fighting with the collision-mesh overlay.
        for link in range(-1, p.getNumJoints(env.robot_id, physicsClientId=env.client)):
            p.changeVisualShape(
                env.robot_id, link, rgbaColor=[0.16, 0.31, 0.48, 1.0],
                physicsClientId=env.client,
            )
        p.changeVisualShape(
            env.robot_id, env.end_link, rgbaColor=[0.16, 0.31, 0.48, 0.0],
            physicsClientId=env.client,
        )

        # The collision body has no visual shape during training. Add an exact
        # same-STL visual proxy for rendering, colocated with the collision body.
        mesh_path = ROOT / "CR35" / "meshes" / "link7.STL"
        visual_shape = p.createVisualShape(
            p.GEOM_MESH,
            fileName=str(mesh_path),
            rgbaColor=[1.0, 0.22, 0.04, 1.0],
            physicsClientId=env.client,
        )
        p.createMultiBody(
            baseMass=0,
            baseCollisionShapeIndex=-1,
            baseVisualShapeIndex=visual_shape,
            basePosition=tool_position,
            baseOrientation=tool_orientation,
            physicsClientId=env.client,
        )

        width, height = 960, 640
        full_view = render_view(
            env, [0.78, -0.15, 0.92], 3.35, 38, -19, width, height, fov=55
        )

        # Render the dense, non-watertight STL directly with Matplotlib. This
        # displays the same triangle surface passed to PyBullet and avoids the
        # TinyRenderer's point-like appearance on the 200k-face mesh.
        mesh = trimesh.load(mesh_path, force="mesh", process=False)
        vertices = np.asarray(mesh.vertices) * 1000.0
        faces = np.asarray(mesh.faces)
        triangles = vertices[faces]

        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure

        detail = Figure(figsize=(9.6, 6.4), dpi=100, facecolor="#f7f8fa")
        FigureCanvasAgg(detail)
        bounds = np.asarray(mesh.bounds) * 1000.0
        center = bounds.mean(axis=0)
        radius = float(np.max(bounds[1] - bounds[0]) / 2)
        face_normals = np.asarray(mesh.face_normals)
        light = np.asarray([0.35, -0.45, 0.82])
        light /= np.linalg.norm(light)
        brightness = 0.38 + 0.62 * np.abs(face_normals @ light)
        base_color = np.asarray([0.94, 0.25, 0.08])
        face_colors = np.column_stack(
            [np.clip(brightness[:, None] * base_color[None, :], 0, 1),
             np.ones(len(brightness))]
        )
        for panel, azimuth in enumerate((-55, 35, 125, 215), start=1):
            axis = detail.add_subplot(2, 2, panel, projection="3d")
            surface = Poly3DCollection(
                triangles,
                facecolors=face_colors,
                edgecolor="none",
                linewidth=0,
                alpha=1.0,
            )
            axis.add_collection3d(surface)
            axis.set_xlim(center[0] - radius, center[0] + radius)
            axis.set_ylim(center[1] - radius, center[1] + radius)
            axis.set_zlim(center[2] - radius, center[2] + radius)
            axis.set_box_aspect([1, 1, 1])
            axis.view_init(elev=20, azim=azimuth)
            axis.set_title(f"view {panel}", pad=2, fontsize=9)
            axis.tick_params(pad=0, labelsize=6)
        detail.suptitle("link7 collision surface from original STL (mm)", fontsize=11)
        detail.subplots_adjust(left=0.02, right=0.98, bottom=0.02, top=0.91,
                               wspace=0.02, hspace=0.08)
        detail.canvas.draw()
        detail_canvas = Image.fromarray(np.asarray(detail.canvas.buffer_rgba())[:, :, :3])

        panel_height = height + 60
        canvas = Image.new("RGB", (width * 2, panel_height), (247, 248, 250))
        canvas.paste(full_view, (0, 60))
        canvas.paste(detail_canvas, (width, 60))
        draw = ImageDraw.Draw(canvas)
        draw.text((24, 18), "CR35 workcell", fill=(25, 35, 48))
        draw.text((width + 24, 18), "link7 exact STL collision mesh", fill=(25, 35, 48))
        OUTPUT.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(OUTPUT)
        print(f"Saved visualization: {OUTPUT}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
