"""Certify a joint grid is blocked when one self-collision pair covers it."""

import argparse
import json
import math
from pathlib import Path

import pybullet as p

from cr35_env import make_cr35_env
from DSAC_train import load_config
from explore_cspace import START


def joint_grid(lower, upper, step):
    """Use multiples of step measured from zero within both joint bounds."""
    return [k * step for k in range(math.ceil((lower - 1e-9) / step),
                                    math.floor((upper + 1e-9) / step) + 1)]


def main():
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=root / "config.yaml")
    parser.add_argument("--output", type=Path,
                        default=root / "cspace_results" / "strict_grid_5deg.json")
    args = parser.parse_args()
    config = load_config(args.config)
    env = make_cr35_env(config=config)
    try:
        client, robot = env.client, env.robot_id
        info = {p.getJointInfo(robot, i, physicsClientId=client)[12].decode():
                p.getJointInfo(robot, i, physicsClientId=client)
                for i in range(p.getNumJoints(robot, physicsClientId=client))}
        wrist, joint6, tool = (info[name] for name in ("limk5", "link6", "link7"))
        if not (joint6[1] == b"joint6" and joint6[2] == p.JOINT_REVOLUTE
                and joint6[16] == wrist[0] and tool[16] == joint6[0]
                and tool[2] == p.JOINT_FIXED
                and env.robot_joint_indices[-1] == joint6[0]):
            raise RuntimeError("The wrist/tool relative pose is not a function of J6 alone")

        nominal_bounds = config["joint_limits_deg"]
        nominal = [joint_grid(-bound, bound, 5) for bound in nominal_bounds]
        urdf_bounds = [p.getJointInfo(robot, i, physicsClientId=client)[8:10]
                       for i in env.robot_joint_indices]
        model = [joint_grid(max(-bound, math.degrees(lo)),
                            min(bound, math.degrees(hi)), 5)
                 for bound, (lo, hi) in zip(nominal_bounds, urdf_bounds)]
        rows = []
        for angle in nominal[-1]:
            joints = START.copy()
            joints[-1] = math.radians(angle)
            env._set_robot_configuration(joints)
            if env.tool_collision is not None:
                collision = (robot, wrist[0]) in env.tool_collision.collisions([robot], False)
                distance = None
            else:
                other = robot if env.link7_concave_id is None else env.link7_concave_id
                other_link = tool[0] if other == robot else -1
                contacts = p.getClosestPoints(robot, other, 0, linkIndexA=wrist[0],
                                              linkIndexB=other_link, physicsClientId=client)
                distance = min((hit[8] for hit in contacts), default=None)
                collision = distance is not None and distance <= 0
            rows.append({"joint6_deg": angle, "distance_m": distance, "collision": collision})

        blocked = {row["joint6_deg"] for row in rows if row["collision"]}

        def counts(grid):
            axis_counts = [len(axis) for axis in grid]
            total = math.prod(axis_counts)
            proven_blocked = math.prod(axis_counts[:-1]) * len(blocked.intersection(grid[-1]))
            return {"axis_counts": axis_counts, "axis_bounds_deg": [[a[0], a[-1]] for a in grid],
                    "total": total, "proven_self_collision": proven_blocked,
                    "unclassified": total - proven_blocked,
                    "collision_free": 0 if proven_blocked == total else None}

        report = {
            "step_deg": 5,
            "link7_collision_mesh": ("concave_trimesh" if config.get("link7_concave_collision", False)
                                     else "convex_hull"),
            "collision_pair": ["limk5", "link7"],
            "collision_backend": "fcl" if env.tool_collision is not None else "bullet",
            "nominal_grid": counts(nominal),
            "nominal_intersect_urdf_grid": counts(model),
            "external_collision_count": None,
            "joint6_checks": rows,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        print(json.dumps({key: value for key, value in report.items()
                          if key != "joint6_checks"}, indent=2))
        print("J6 grid points checked:", len(rows), "blocked:", len(blocked))
        if blocked and env.tool_collision is None:
            distances = [row["distance_m"] for row in rows if row["joint6_deg"] in blocked]
            print("Penetration range (mm):", -max(distances) * 1000, -min(distances) * 1000)
    finally:
        env.close()


if __name__ == "__main__":
    main()
