"""Reproduce each tool contact with exact tool mesh and identify the human link."""

from run import RESULT, folder, selected, exp
from contact_audit import name
from verify_results import write_csv
import pybullet as pb
import numpy as np
import csv
from pathlib import Path
import argparse


def main(root):
    cases = {rec["scenario"]["scenario_id"]: rec["scenario"] for rec in selected()[0]}
    with (root / "contacts.csv").open(encoding="utf-8-sig") as file:
        cases_hit = [r for r in csv.DictReader(file) if r["contact"] == "tool_human"]
    env = exp.Task()
    try:
        for r in cases_hit:
            sid = int(r["scenario_id"])
            env.reset(options={"scenario": cases[sid]})
            path = folder(root, r["group"], int(r["delay_ms"])) / f"{sid}.npz"
            with np.load(path) as z:
                q = z["q_v_a_j"][-1, 0]
            env._set_robot_configuration(q)
            env._set_human_pose(
                env.human_phase + int(r["contact_ms"]) * 0.001, env.human_base_position
            )
            pb.performCollisionDetection(physicsClientId=env.client)
            hits = env.tool_collision.collisions([env.human_id], first_only=False)
            if not hits:
                raise ValueError("contact did not reproduce")
            r["body_pair"] = " | ".join(
                "link7/" + name(h, j, env.client) for h, j in hits
            )
            print(r["group"], r["delay_ms"], sid, r["body_pair"])
        if cases_hit:
            write_csv(root / "tool_contacts.csv", cases_hit)
    finally:
        env.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=RESULT)
    main(p.parse_args().out)
