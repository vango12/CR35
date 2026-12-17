"""Recreate contacts on the full model without relying on the seven-point distance."""

from cohort import OUT, selected, sha
import argparse
import csv
import json
import numpy as np
import pybullet as pb
from cr35_ruckig_env import Task


def name(body, link, client):
    return (
        pb.getJointInfo(body, link, physicsClientId=client)[12]
        if link >= 0
        else pb.getBodyInfo(body, physicsClientId=client)[0]
    ).decode()


def audit(env, s, file, row, linear=False):
    env.reset(options={"scenario": s})
    if not linear and sha(file) != row["trace_sha256"]:
        raise ValueError("mismatched trace")
    with np.load(file) as data:
        block = data["controller_q_v_a_j" if linear else "q_v_a_j"]
        t = len(block)
        assert t == row["samples"]
    for end in range(t - 1, t + 1):
        env._set_robot_configuration(block[end - 1, 0])
        env._set_human_pose(env.human_phase + end * 0.001, env.human_base_position)
        env._is_collision(full=True)
        if end == t - 1 and env.last_hit:
            raise AssertionError(f"earlier contact {file} {env.last_hit}")
    if env.last_hit != row.get("contact", row.get("collision_type")):
        raise AssertionError(f"contact did not replay {file} {env.last_hit}")
    client = env.client
    pts = pb.getContactPoints(
        bodyA=env.robot_id, bodyB=env.human_id, physicsClientId=client
    )
    parts = sorted(
        {
            name(env.robot_id, p[3], client) + "/" + name(env.human_id, p[4], client)
            for p in pts
        }
    )
    gap = float(env._capsule_features(env._human_keypoints())[0].min() * 1000)
    switch = row.get("switch_ms")
    return dict(
        group=file.parent.name,
        scenario_id=s["scenario_id"],
        kind=s["kind"],
        contact=env.last_hit,
        contact_ms=t,
        after_switch_ms=t - switch if switch is not None else "",
        body_pair=" | ".join(parts),
        manifold_gap_mm=min([p[8] * 1000 for p in pts], default=None),
        closest_query_mm=min(
            [
                p[8] * 1000
                for p in pb.getClosestPoints(
                    env.robot_id, env.human_id, 0.1, physicsClientId=client
                )
            ],
            default=None,
        ),
        capsule_gap_mm=gap,
        previous_tick_clear=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=type(OUT), default=OUT / "factorial")
    p.add_argument("--partial", action="store_true")
    args = p.parse_args()
    records = {c["scenario"]["scenario_id"]: c["scenario"] for c in selected()[0]}
    env = Task()
    rows = []
    try:
        files = sorted(args.root.glob("*/70*.json")) + sorted(
            OUT.glob("linear*/70*.json")
        )
        if not args.partial and len(files) != 300:
            raise ValueError("incomplete run")
        for f in files:
            row = json.loads(f.read_text())
            if not row["collision"]:
                continue
            info = audit(
                env,
                records[int(f.stem)],
                f.with_suffix(".npz"),
                row,
                f.parent.name.startswith("linear"),
            )
            rows.append(info)
            print(info, flush=True)
        if rows and not args.partial:
            with (args.root / "contacts.csv").open(
                "w", encoding="utf-8-sig", newline=""
            ) as f:
                writer = csv.DictWriter(f, fieldnames=rows[0].keys())
                writer.writeheader()
                writer.writerows(rows)
    finally:
        env.close()


if __name__ == "__main__":
    main()
