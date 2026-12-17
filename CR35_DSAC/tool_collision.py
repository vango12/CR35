"""Query the concave tool STL without moving a static Bullet collision body."""

from pathlib import Path

import fcl
import numpy as np
import pybullet as p
from scipy.spatial import ConvexHull


def mesh_geometry(path, scale, convex):
    # The CAD assets in this workcell use binary STL.
    with Path(path).open("rb") as stream:
        stream.seek(80)
        count = int.from_bytes(stream.read(4), "little")
        records = np.fromfile(stream, dtype=np.dtype([
            ("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2"),
        ]))
    if count == 0 or count != len(records):
        raise ValueError(f"Invalid binary STL: {path}")
    vertices = records["vertices"].reshape(-1, 3).astype(float) * scale
    if convex:
        vertices = np.unique(vertices, axis=0)
        hull = ConvexHull(vertices)
        faces = hull.simplices.copy()
        triangles = vertices[faces]
        normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        inward = np.einsum("ij,ij->i", normals, hull.equations[:, :3]) < 0
        faces[inward] = faces[inward][:, [0, 2, 1]]
        indices = np.full((len(faces), 4), 3, dtype=np.int32)
        indices[:, 1:] = faces
        return fcl.Convex(vertices, len(faces), indices.ravel()), vertices
    faces = np.arange(len(vertices), dtype=np.int32).reshape(-1, 3)
    model = fcl.BVHModel()
    model.beginModel(len(faces), len(vertices))
    model.addSubModel(vertices, faces)
    model.endModel()
    return model, vertices


class ToolCollision:
    def __init__(self, env, mesh_path):
        self.client = env.client
        self.robot = env.robot_id
        self.tool_link = env.end_link
        mount = p.getJointInfo(self.robot, self.tool_link, physicsClientId=self.client)[16]
        self.geometry = []
        model, vertices = mesh_geometry(mesh_path, [1, 1, 1], False)
        self.geometry.append(model)
        self.tool = fcl.CollisionObject(model)
        self.center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
        self.extents = (vertices.max(axis=0) - vertices.min(axis=0)) / 2
        self.request = fcl.CollisionRequest()
        self.targets = {}
        bodies = [self.robot, env.human_id, *env.scene_ids["urdfs"], *env.scene_ids["boxes"]]
        for body in bodies:
            links = {}
            for link in range(-1, p.getNumJoints(body, physicsClientId=self.client)):
                if body == self.robot and link in (self.tool_link, mount):
                    continue
                shapes = []
                for shape in p.getCollisionShapeData(body, link, physicsClientId=self.client):
                    kind, dimensions, filename, position, orientation = shape[2:]
                    if kind == p.GEOM_MESH:
                        model, _ = mesh_geometry(filename.decode(), dimensions, body == self.robot)
                    elif kind == p.GEOM_BOX:
                        model = fcl.Box(*dimensions)
                    elif kind == p.GEOM_SPHERE:
                        model = fcl.Sphere(dimensions[0])
                    elif kind == p.GEOM_CAPSULE:
                        model = fcl.Capsule(dimensions[1], dimensions[0])
                    else:
                        raise ValueError(f"Unsupported collision shape {kind} on {body}/{link}")
                    self.geometry.append(model)
                    shapes.append((fcl.CollisionObject(model), position, orientation))
                if shapes:
                    links[link] = shapes
            self.targets[body] = links

    @staticmethod
    def _rotation(quaternion):
        return np.asarray(p.getMatrixFromQuaternion(quaternion)).reshape(3, 3)

    def collisions(self, bodies, first_only=True):
        state = p.getLinkState(self.robot, self.tool_link, computeForwardKinematics=True,
                               physicsClientId=self.client)
        position = np.asarray(state[4])
        rotation = self._rotation(state[5])
        self.tool.setTransform(fcl.Transform(rotation, position))
        center = position + rotation @ self.center
        extents = np.abs(rotation) @ self.extents + 1e-5
        low, high = center - extents, center + extents
        hits = []
        for body in bodies:
            for link, shapes in self.targets[body].items():
                other_low, other_high = p.getAABB(body, link, physicsClientId=self.client)
                if any(high[i] < other_low[i] or low[i] > other_high[i] for i in range(3)):
                    continue
                if link == -1:
                    pose = p.getBasePositionAndOrientation(body, physicsClientId=self.client)
                else:
                    pose = p.getLinkState(body, link, computeForwardKinematics=True,
                                          physicsClientId=self.client)[:2]
                for obj, offset, orientation in shapes:
                    xyz, quat = p.multiplyTransforms(*pose, offset, orientation)
                    obj.setTransform(fcl.Transform(self._rotation(quat), np.asarray(xyz)))
                    if fcl.collide(self.tool, obj, self.request, fcl.CollisionResult()):
                        hits.append((body, link))
                        if first_only:
                            return hits
                        break
        return hits
