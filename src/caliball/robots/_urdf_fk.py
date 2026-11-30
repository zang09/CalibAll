"""Minimal URDF forward kinematics (fixed / revolute / continuous / prismatic joints, mimic joints) with the visual
meshes' poses: the robot models built from UniHeC's own URDFs (franka_unihec.py, r1pro_unihec.py).  Not upstream."""

from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _origin(el):
    T = np.eye(4)
    o = el.find("origin") if el is not None else None
    if o is not None:
        T[:3, :3] = _rpy(*[float(v) for v in o.get("rpy", "0 0 0").split()])
        T[:3, 3] = [float(v) for v in o.get("xyz", "0 0 0").split()]
    return T


def _axis_angle(axis, a):
    axis = np.asarray(axis, np.float64) / np.linalg.norm(axis)
    K = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    T = np.eye(4)
    T[:3, :3] = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
    return T


class _Urdf:
    def __init__(self, path: Path):
        root = ET.parse(path).getroot()
        self.visuals = []                                     # (link, T_link_visual, mesh rel path)
        for link in root.findall("link"):
            for v in link.findall("visual"):
                m = v.find("geometry/mesh")
                if m is None:
                    continue
                assert m.get("scale") in (None, "1 1 1"), "mesh scale not supported"
                self.visuals.append((link.get("name"), _origin(v), m.get("filename")))
        self.joints = {}                                      # child -> (parent, T_origin, type, axis, name, mimic)
        for j in root.findall("joint"):
            mim = j.find("mimic")
            ax = j.find("axis")
            self.joints[j.find("child").get("link")] = (
                j.find("parent").get("link"), _origin(j), j.get("type"),
                [float(v) for v in (ax.get("xyz") if ax is not None else "1 0 0").split()], j.get("name"),
                None if mim is None else (mim.get("joint"), float(mim.get("multiplier", 1)), float(mim.get("offset", 0))))
        children = set(self.joints)
        self.root = next(l.get("name") for l in root.findall("link") if l.get("name") not in children)

    def link_poses(self, qmap: dict) -> dict:
        out = {self.root: np.eye(4)}

        def pose(link):
            if link in out:
                return out[link]
            parent, To, typ, axis, name, mim = self.joints[link]
            a = qmap.get(name, 0.0)
            if mim is not None:
                a = mim[1] * qmap.get(mim[0], 0.0) + mim[2]
            T = pose(parent) @ To
            if typ in ("revolute", "continuous"):
                T = T @ _axis_angle(axis, a)
            elif typ == "prismatic":
                Tp = np.eye(4); Tp[:3, 3] = np.asarray(axis) * a
                T = T @ Tp
            out[link] = T
            return T

        for l in list(self.joints):
            pose(l)
        return out
