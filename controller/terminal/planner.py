"""Typed bridge for the offline C++ controller. Lengths in m, angles in rad."""

from pathlib import Path
import ctypes as ct
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[2]
DLL = ROOT / "build/frozen20/Release/cr35_terminal.dll"
URDF = ROOT / "CR35_DSAC/CR35/urdf/CR35.urdf"
MODES = ("zero", "pass", "zero_goal", "pass_goal")
DT = 0.001


def transforms():
    chain = []
    parent = "base_link"
    for j in ET.parse(URDF).findall("joint"):
        if j.find("parent").get("link") != parent:
            raise ValueError("unexpected chain")
        parent = j.find("child").get("link")
        if len(chain) < 6:
            if j.get("type") != "revolute" or not np.array_equal(
                np.fromstring(j.find("axis").get("xyz"), sep=" "), [0, 0, 1]
            ):
                raise ValueError("expected local revolute z axis")
        elif j.get("type") != "fixed":
            raise ValueError("expected fixed tool")
        org = j.find("origin")
        xyz = np.fromstring(org.get("xyz"), sep=" ")
        rpy = np.fromstring(org.get("rpy"), sep=" ")
        chain.append(np.r_[xyz, Rotation.from_euler("xyz", rpy).as_quat()])
    if len(chain) != 7 or parent != "link7":
        raise ValueError("expected six joints and link7 TCP")
    return np.asarray(chain, dtype=float)


class Planner:
    def __init__(self, dll=DLL):
        self.chain = transforms()
        self.lib = ct.CDLL(str(Path(dll).resolve(strict=True)))

        def arr(*shape):
            return np.ctypeslib.ndpointer(
                dtype=np.float64, shape=shape, flags="C_CONTIGUOUS"
            )

        self.lib.cr35_plan.argtypes = [
            arr(7, 7),
            arr(2, 6),
            arr(7),
            arr(3, 6),
            arr(6),
            ct.c_int,
            arr(100, 4, 6),
            arr(1600, 4, 6),
            arr(1600, 4, 6),
            arr(26),
        ]
        self.lib.cr35_plan.restype = ct.c_int

    def reset(self, env):
        # Same task pose as the observed TCP error. No offline IK or expert path.
        self.goal = np.r_[env.goal_position, env.goal_orientation].astype(float)
        self.bounds = np.array([env.lower_limits, env.upper_limits], dtype=float)

    def plan(self, state, action, mode):
        if mode not in range(5):
            raise ValueError("unknown mode")
        track = np.empty((100, 4, 6))
        brake = np.empty((1600, 4, 6))
        final = np.empty_like(brake)
        diag = np.empty(26)
        rc = self.lib.cr35_plan(
            self.chain,
            self.bounds,
            self.goal,
            np.ascontiguousarray(state, dtype=float),
            np.ascontiguousarray(action, dtype=float),
            mode,
            track,
            brake,
            final,
            diag,
        )
        if rc:
            raise ValueError(f"cr35_plan rejected input or trajectory ({rc})")
        return (
            track[: 0 if mode == 4 else 100],
            brake[: int(diag[3])],
            final[: int(diag[5])],
            diag,
        )
