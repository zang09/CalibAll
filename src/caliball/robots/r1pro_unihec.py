"""Galaxea R1 Pro exactly as the UniHeC R1 Pro scene server renders it (tools/research/r1pro_sim.py).

Robot model only (not part of upstream CalibAll): BEHAVIOR's r1pro.urdf (UniHeC data/behavior/r1pro/urdf, mounted
read-only at third_party/urdf/unihec_r1pro/), every visual mesh (base, wheels, torso, head ZED, both arms, grippers,
wrist RealSenses), FK from the URDF itself, expressed in torso_link4 (the frame of the server's head-camera w2c): the
torso at BEHAVIOR's reset pose (1.025, -1.45, -0.47, 0), wheels and steering at 0, fingers at 0, as the server sets them.

q: (14,) = left arm joints 1-7, right arm joints 1-7.
Dual arm as CalibAll's ALOHA / DualArmTF: n_arms = 2, fkine_flange (2, 4, 4) = [left, right] last arm link
(left_arm_link7 / right_arm_link7, the wrist flange before the gripper, as ALOHA's fl_link6 / fr_link6); CoarseInit
tracks the arm of arm_index (the web page's arm selector, default Left).
fkine_all: (1, n_meshes, 4, 4), all meshes rendered together (the whole robot is in the head camera's mask).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from caliball.robots._base import BaseTF
from caliball.robots._registry import register_robot
from caliball.robots._urdf_fk import _Urdf

_REL = "third_party/urdf/unihec_r1pro"
TORSO = [1.025, -1.45, -0.47, 0.0]


def _urdf_path():
    for root in (Path(__file__).resolve().parents[3], Path.cwd()):
        for name in ("r1pro_d405.urdf", "r1pro.urdf"):          # the server's model since 2026-12-01 (D405 wrist cameras:
            p = root / _REL / name                               # UniHeC assets/urdf/r1pro_d405 mounted), else BEHAVIOR's
            if p.exists():
                return p
    return None


if _urdf_path() is not None:                                   # registered only where the URDF is mounted

    @register_robot("r1pro_unihec")
    class R1ProUniHeCTF(BaseTF):
        n_arms = 2
        ARM_JOINTS = [f"left_arm_joint{i}" for i in range(1, 8)] + [f"right_arm_joint{i}" for i in range(1, 8)]
        FLANGES = ["left_arm_link7", "right_arm_link7"]
        TCP_LINKS = ["left_gripper_link", "right_gripper_link"]
        BASE = "torso_link4"

        _urdf = _Urdf(_urdf_path())
        LINK_NAMES = [v[0] for v in _urdf.visuals]
        MESH_PATHS = [f"{_REL}/{v[2]}" for v in _urdf.visuals]

        def __init__(self, **kwargs):
            self.grasp_point_R_align = self._build_grasp_point_R_align(kwargs.get("grasp_point_rotation_align"))

        def _poses(self, q):
            q = np.asarray(q, np.float64).reshape(-1)
            qm = dict(zip(self.ARM_JOINTS, q[:14]))
            qm.update({f"torso_joint{k + 1}": v for k, v in enumerate(TORSO)})
            P = self._urdf.link_poses(qm)
            Ti = np.linalg.inv(P[self.BASE])
            return {k: Ti @ v for k, v in P.items()}

        def fkine_flange(self, q):
            P = self._poses(q)
            return np.stack([P[l] for l in self.FLANGES])

        def _fkine_tcp_raw(self, q):
            P = self._poses(q)
            return np.stack([P[l] for l in self.TCP_LINKS])

        def fkine_all(self, q):
            P = self._poses(q)
            return np.stack([P[l] @ Tv for l, Tv, _ in self._urdf.visuals])[np.newaxis]

        def gripper_scalars(self, q):
            return np.zeros(2)
