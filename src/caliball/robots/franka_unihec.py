"""Franka Panda + Robotiq 2F-85 exactly as the UniHeC SAPIEN bench renders it.

Robot model only (not part of upstream CalibAll): the URDF the scene server loads
(UniHeC assets/urdf/panda_2f85/panda_2f85.urdf, copied with its visual meshes to
third_party/urdf/unihec_panda_2f85/): the DROID-style coupling (robotiq_coupling_90) and the wrist-camera
bracket + endcap on panda_link8, the 2F-85 13.9 mm above panda_link8 at its mounted yaw, the gripper at
the open configuration (0) the server renders.  FK is computed from the URDF itself (fixed/revolute
joints, mimic joints followed), so every visual mesh sits where SAPIEN puts it.

q: (7,) or (8,) = 7 arm joints [+ gripper driver angle, default 0 = open].
fkine_flange: panda_link8 (CalibAll's tracked point, same as franka / franka_robotiq).
fkine_all: one pose per visual mesh, in MESH_PATHS order.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from caliball.robots._base import BaseTF
from caliball.robots._registry import register_robot
from caliball.robots._urdf_fk import _Urdf

_REL = "third_party/urdf/unihec_panda_2f85"


def _urdf_path() -> Path:
    for root in (Path(__file__).resolve().parents[3], Path.cwd()):
        p = root / _REL / "panda_2f85.urdf"
        if p.exists():
            return p
    raise FileNotFoundError(f"{_REL}/panda_2f85.urdf (run from the CalibAll root)")


@register_robot("franka_robotiq_unihec")
class FrankaRobotiqUniHeCTF(BaseTF):
    ARM_JOINTS = [f"panda_joint{i}" for i in range(1, 8)]
    GRIPPER_JOINT = "robotiq_2f_85_right_driver_joint"
    TCP_NAME = "tcp"

    _urdf = _Urdf(_urdf_path())
    LINK_NAMES = [v[0] for v in _urdf.visuals]
    MESH_PATHS = [f"{_REL}/{v[2]}" for v in _urdf.visuals]

    def __init__(self, **kwargs):
        self.grasp_point_R_align = self._build_grasp_point_R_align(kwargs.get("grasp_point_rotation_align"))

    def _poses(self, q):
        q = np.asarray(q, np.float64).reshape(-1)
        qm = dict(zip(self.ARM_JOINTS, q[:7]))
        qm[self.GRIPPER_JOINT] = float(q[7]) if q.size > 7 else 0.0
        return self._urdf.link_poses(qm)

    def fkine_flange(self, q):
        return self._poses(q)["panda_link8"][np.newaxis]

    def _fkine_tcp_raw(self, q):
        return self._poses(q)[self.TCP_NAME][np.newaxis]

    def fkine_all(self, q):
        P = self._poses(q)
        return np.stack([P[l] @ Tv for l, Tv, _ in self._urdf.visuals])[np.newaxis]
