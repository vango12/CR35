"""Sample the static CR35 configuration space and screen hole IK branches."""

import argparse
from itertools import combinations
import json
import math
from pathlib import Path

import numpy as np
import pybullet as p
from scipy.spatial import cKDTree

from cr35_env import _quat_error, make_cr35_env
from DSAC_train import load_config


START = np.array([.066, -.331, -2.344, 1.785, .264, -.066])


class CollisionChecker:
    def __init__(self, env, excluded_self_pairs=()):
        self.env = env
        self.robot = env.robot_id
        self.client = env.client
        self.bodies = env.scene_ids['urdfs'] + env.scene_ids['boxes']
        self.excluded_self_pairs = set(excluded_self_pairs)
        count = p.getNumJoints(self.robot, physicsClientId=self.client)
        self.parents = [p.getJointInfo(self.robot, i, physicsClientId=self.client)[16]
                        for i in range(count)]
        self.self_candidates = [(a, b) for a, b in combinations(range(-1, count), 2)
                                if self.parents[b] != a]

    def collisions(self, q):
        self.env._set_robot_configuration(q)
        # Explicit queries also check grandparent pairs excluded by the URDF
        # loader. Neighboring links are mechanical mating pairs.
        if self.env.config.get("link7_concave_collision", False):
            # A whole-body query also compares link7 to itself. Query distinct
            # links explicitly to avoid concave-vs-concave self queries.
            bounds = [p.getAABB(self.robot, i, physicsClientId=self.client)
                      for i in range(-1, len(self.parents))]
            self_pairs = []
            for a, b in self.self_candidates:
                alo, ahi = bounds[a + 1]
                blo, bhi = bounds[b + 1]
                if any(ahi[k] < blo[k] or bhi[k] < alo[k] for k in range(3)):
                    continue
                hits = p.getClosestPoints(self.robot, self.robot, 0, linkIndexA=a,
                                          linkIndexB=b, physicsClientId=self.client)
                if any(hit[8] <= 0 for hit in hits):
                    self_pairs.append((a, b))
        else:
            points = p.getClosestPoints(self.robot, self.robot, 0, physicsClientId=self.client)
            self_pairs = sorted({(hit[3], hit[4]) for hit in points
                                 if hit[3] < hit[4] and self.parents[hit[4]] != hit[3]
                                 and hit[8] <= 0})
        # link7 is represented by an exact static concave trimesh.  Query it
        # separately because it is intentionally absent from the robot URDF's
        # collision shapes.  The link7 mounting pair is a mechanical contact,
        # while contacts with every other robot link are self-collisions.
        if self.env.link7_concave_id is not None:
            parent = p.getJointInfo(self.robot, self.env.end_link,
                                    physicsClientId=self.client)[16]
            contacts = p.getClosestPoints(self.robot, self.env.link7_concave_id, 0,
                                          physicsClientId=self.client)
            for hit in contacts:
                link = hit[3]
                if link not in (self.env.end_link, parent) and hit[8] <= 0:
                    self_pairs.append(tuple(sorted((link, self.env.end_link))))
            self_pairs = sorted(set(self_pairs))
        external = []
        for body in self.bodies:
            if p.getClosestPoints(self.robot, body, 0, physicsClientId=self.client):
                external.append(body)
        if self.env.tool_collision is not None:
            tool = self.env.end_link
            for body, link in self.env.tool_collision.collisions([self.robot, *self.bodies], False):
                if body == self.robot:
                    self_pairs.append(tuple(sorted((link, tool))))
                else:
                    external.append(body)
            self_pairs = sorted(set(self_pairs))
            external = sorted(set(external))
        return self_pairs, external

    def clear(self, q):
        pairs, external = self.collisions(q)
        return not external and self.excluded_self_pairs.issuperset(pairs)

    def edge_clear(self, start, end, resolution):
        steps = max(1, math.ceil(np.max(np.abs(end - start)) / resolution))
        return all(self.clear(start + (end - start) * (i / steps))
                   for i in range(1, steps))


def hole_pose(env, hole):
    # Use the same pose convention as the training environment.
    original = env.hole_links
    try:
        env.hole_links = {hole: original[hole]}
        _, position, orientation = env._select_random_hole_goal()
        return position, orientation
    finally:
        env.hole_links = original


def screen_ik(env, checker, target, samples, poses, seed_count):
    position, orientation = target
    distances = np.linalg.norm(poses[:, :3] - position, axis=1)
    nearest = np.argsort(distances, kind='stable')[:seed_count // 2]
    diverse = np.linspace(0, len(samples) - 1, seed_count - len(nearest), dtype=int)
    trials = np.unique(np.concatenate((nearest, diverse)))
    solutions = []
    free = []
    seen = []
    for index in trials:
        seed = samples[index]
        # restPoses sets a bias. The actual joint state sets the IK branch.
        env._set_robot_configuration(seed)
        q = env._goal_ik(position, orientation, seed)
        if q is None:
            continue
        xyz, quat = env._robot_pose()
        position_error = float(np.linalg.norm(xyz - position))
        angle_error = math.degrees(_quat_error(quat, orientation))
        if position_error > 0.002 or angle_error > 2.0:
            continue
        if any(np.max(np.abs((q - previous + np.pi) % (2 * np.pi) - np.pi)) < .08
               for previous in seen):
            continue
        seen.append(q)
        self_pairs, external = checker.collisions(q)
        solutions.append(dict(q_rad=q.tolist(), position_error_mm=position_error * 1000,
                              orientation_error_deg=angle_error, self_pairs=self_pairs,
                              external_body_ids=external))
        if not external and checker.excluded_self_pairs.issuperset(self_pairs):
            free.append(q)
    return len(trials), solutions, free


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=Path(__file__).with_name('config.yaml'))
    parser.add_argument('--output', type=Path, default=Path(__file__).with_name('cspace_results'))
    parser.add_argument('--samples', type=int, default=3000)
    parser.add_argument('--ik-seeds', type=int, default=160)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--exclude-wrist-tool-pair', action='store_true',
                        help='Provisional study only: exclude limk5/link7; strict counts are still reported.')
    args = parser.parse_args()
    if args.samples < 1 or args.ik_seeds < 2:
        parser.error('samples must be positive and ik-seeds at least 2')

    config = load_config(args.config)
    env = make_cr35_env(config=config, seed=args.seed)
    try:
        indices = {p.getJointInfo(env.robot_id, i, physicsClientId=env.client)[12].decode(): i
                   for i in range(p.getNumJoints(env.robot_id, physicsClientId=env.client))}
        excluded = ([tuple(sorted((indices['limk5'], indices['link7'])))]
                    if args.exclude_wrist_tool_pair else [])
        checker = CollisionChecker(env, excluded)
        joint_info = [p.getJointInfo(env.robot_id, i, physicsClientId=env.client)
                      for i in env.robot_joint_indices]
        lower = np.maximum(env.lower_limits, [j[8] for j in joint_info])
        upper = np.minimum(env.upper_limits, [j[9] for j in joint_info])
        env.lower_limits, env.upper_limits = lower, upper
        names = {body: p.getBodyInfo(body, physicsClientId=env.client)[1].decode()
                 for body in checker.bodies}
        rng = np.random.default_rng(args.seed)
        targets = {hole: hole_pose(env, hole) for hole in env.hole_links}
        centers = [START]
        for position, orientation in targets.values():
            env._set_robot_configuration(START)
            candidate = env._goal_ik(position, orientation, START)
            if candidate is not None:
                centers.append(candidate)
        local_count = args.samples // 2
        local = np.asarray(centers)[rng.integers(len(centers), size=local_count)]
        local = np.clip(local + rng.normal(0, .55, local.shape), lower, upper)
        candidates = np.vstack((rng.uniform(lower, upper, (args.samples - local_count, 6)), local))
        samples, poses = [], []
        self_count = external_count = strict_free_count = 0
        start_collisions = checker.collisions(START)
        for q in candidates:
            self_pairs, external = checker.collisions(q)
            self_count += bool(self_pairs)
            external_count += bool(external)
            strict_free_count += not self_pairs and not external
            if not external and checker.excluded_self_pairs.issuperset(self_pairs):
                samples.append(q)
                xyz, quat = env._robot_pose()
                poses.append([*xyz, *quat])
        if not samples:
            args.output.mkdir(parents=True, exist_ok=True)
            report = dict(seed=args.seed, sampled=args.samples, free_count=0,
                          strict_free_count=strict_free_count, excluded_self_pairs=excluded,
                          samples_with_self_collision=self_count, samples_with_external_collision=external_count,
                          start_collisions=dict(self_pairs=start_collisions[0], external_body_ids=start_collisions[1]))
            (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
            print('No free samples under the selected collision checks', flush=True)
            return
        samples, poses = np.asarray(samples), np.asarray(poses)
        anchor_index = int(np.argmin(np.linalg.norm(samples - START, axis=1)))
        actual_start_free = checker.clear(START)
        if actual_start_free:
            anchor_index = len(samples)
            env._set_robot_configuration(START)
            xyz, quat = env._robot_pose()
            samples = np.vstack((samples, START))
            poses = np.vstack((poses, [*xyz, *quat]))

        # Grow one connected component. Limit the neighbor radius so coarse
        # samples are linked only by short, explicitly checked interpolations.
        tree = cKDTree(samples)
        parent = np.full(len(samples), -1, dtype=int)
        parent[anchor_index] = anchor_index
        pending = [anchor_index]
        for node in pending:
            _, neighbors = tree.query(samples[node], k=min(16, len(samples)), distance_upper_bound=1.25)
            for neighbor in np.atleast_1d(neighbors):
                if neighbor == len(samples) or parent[neighbor] >= 0:
                    continue
                if checker.edge_clear(samples[node], samples[neighbor], .04):
                    parent[neighbor] = node
                    pending.append(neighbor)
        connected = np.asarray(pending)
        report = dict(seed=args.seed, sampled=args.samples, free_count=len(samples) - actual_start_free,
                      strict_free_count=strict_free_count, excluded_self_pairs=excluded,
                      provisional=bool(excluded), robot_links=indices,
                      samples_with_self_collision=self_count, samples_with_external_collision=external_count,
                      self_collision_exclusion='same link and direct parent-child pairs', scene_bodies=names,
                      human_in_static_checks=False, edge_spacing_rad=.04, start_q_rad=START.tolist(),
                      start_collisions=dict(self_pairs=start_collisions[0], external_body_ids=start_collisions[1]),
                      anchor_index=anchor_index, anchor_q_rad=samples[anchor_index].tolist(),
                      connected_count=len(connected), connected_to_nominal_start=actual_start_free, holes={})
        print('Sampled', args.samples, 'free', report['free_count'], 'connected', len(connected), flush=True)
        for hole, target in targets.items():
            trials, solutions, free = screen_ik(env, checker, target, samples, poses, args.ik_seeds)
            routes = []
            for q in free:
                options = connected[np.argsort(np.linalg.norm(samples[connected] - q, axis=1))[:16]]
                for index in options:
                    if not checker.edge_clear(samples[index], q, .02):
                        continue
                    nodes = [int(index)]
                    while nodes[-1] != anchor_index:
                        nodes.append(int(parent[nodes[-1]]))
                    path = [*samples[nodes[::-1]], q]
                    if all(checker.edge_clear(a, b, .02) for a, b in zip(path, path[1:])):
                        routes.append(np.asarray(path).tolist())
                        break
            report['holes'][hole] = dict(target_position_m=target[0].tolist(), target_quaternion_xyzw=list(target[1]),
                                          seed_trials=trials, ik_branches=solutions, free_branches=len(free),
                                          routes_from_anchor_rad=routes)
            print(f'hole{hole}: {trials} seeds, {len(solutions)} branches, {len(free)} free, {len(routes)} routes', flush=True)
        args.output.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.output / 'samples.npz', q_rad=samples, pose_xyz_quat=poses,
                            parent_index=parent, lower_rad=lower, upper_rad=upper)
        (args.output / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    finally:
        env.close()


if __name__ == '__main__':
    main()
