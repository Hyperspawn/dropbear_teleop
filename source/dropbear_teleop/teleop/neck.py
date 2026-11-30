"""The neck: a Stewart platform of six lead-screw legs, and its inverse kinematics from the CAD.

Hardware (github.com/Hyperspawn/Dropbear-Neck-Assembly): six NEMA 17 steppers on M8 lead screws (T8, 2 mm pitch), a universal joint at
each end of each leg, an ESP32 running FastAccelStepper. The USD models the same six legs as prismatic joints
``head_LeadScrew1..6``: position 0 is the leg fully retracted (the head at its lowest), and the leg extends as the
position goes negative, down to -50 mm. The head rides on the leg tops.

The inverse kinematics is exact for the geometry, not a linear mix: for a head pose, each leg's length is the distance
from its base universal joint to its top universal joint, and the extension is that length minus the rest length. The
joint centres come from the USD (``logs/calibrate_settle/usd_joint_frames.json``): a universal joint's centre is where
its two revolute axes pass closest. A pose is a rotation about the centre of the six top joints, then a translation.

Stdlib + numpy.
"""
from __future__ import annotations

import functools
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
USD_FRAMES = REPO / "logs" / "calibrate_settle" / "usd_joint_frames.json"
SCREWS: tuple[str, ...] = tuple(f"head_LeadScrew{i}" for i in range(1, 7))
HEAD_BODY = "head_u_joint_center__8__1"
STROKE_M = 0.050          # usable extension of each leg (USD limit -0.05 .. 0)
MARGIN_M = 0.002          # kept off both ends of the stroke
NEUTRAL_RISE_M = 0.020    # the head's working height above the bottom: room to tilt every way


def _closest_point(p1, d1, p2, d2) -> np.ndarray:
    """Midpoint of the shortest segment between two lines (a universal joint's centre from its two axes)."""
    d1, d2 = d1 / np.linalg.norm(d1), d2 / np.linalg.norm(d2)
    w = p1 - p2
    a, b, c, d, e = d1 @ d1, d1 @ d2, d2 @ d2, d1 @ w, d2 @ w
    den = a * c - b * b
    if abs(den) < 1e-9:
        return (p1 + p2) / 2
    s, t = (b * e - c * d) / den, (a * e - b * d) / den
    return ((p1 + s * d1) + (p2 + t * d2)) / 2


def _axis_w(joint: dict, bodies: dict) -> np.ndarray:
    from dropbear_teleop.motion.rotations import quat_to_matrix

    if joint.get("axis0_w") and np.linalg.norm(joint["axis0_w"]) > 0.5:
        return np.asarray(joint["axis0_w"], dtype=float)
    r0 = quat_to_matrix(np.asarray(bodies[joint["body0"]]["quat_w_wxyz"], dtype=float))
    rl = quat_to_matrix(np.asarray(joint["local_rot0"], dtype=float))
    return r0 @ rl @ np.array({"X": [1.0, 0, 0], "Y": [0, 1.0, 0], "Z": [0, 0, 1.0]}.get(joint.get("axis_local") or "X"))


@functools.lru_cache(maxsize=1)
def geometry(path: str = str(USD_FRAMES)) -> dict:
    """Base and top joint centres of the six legs (world frame at rest; the torso does not move in that frame)."""
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    joints = d["joints"] if isinstance(d["joints"], list) else [dict(v, name=k) for k, v in d["joints"].items()]
    bodies = d["bodies"]
    by_name = {j["name"]: j for j in joints}
    by_child = {j["body1"]: j for j in joints if not j.get("excluded")}
    by_parent: dict = {}
    for j in joints:
        if not j.get("excluded"):
            by_parent.setdefault(j["body0"], []).append(j)
    base, top, axis = [], [], []
    for name in SCREWS:
        screw = by_name[name]
        b2 = by_child[screw["body0"]]
        b1 = by_child[b2["body0"]]
        base.append(_closest_point(np.array(b1["anchor0_w"]), _axis_w(b1, bodies), np.array(b2["anchor0_w"]), _axis_w(b2, bodies)))
        t1 = next(j for j in by_parent[screw["body1"]] if j["type"].endswith("RevoluteJoint"))
        nxt = [j for j in by_parent.get(t1["body1"], []) if j["type"].endswith("RevoluteJoint")]
        if nxt:
            top.append(_closest_point(np.array(t1["anchor0_w"]), _axis_w(t1, bodies), np.array(nxt[0]["anchor0_w"]), _axis_w(nxt[0], bodies)))
        else:  # leg 1: the head body carries the top joint's second axis, so only one revolute is left
            top.append(np.array(t1["anchor0_w"], dtype=float))
        axis.append(-_axis_w(screw, bodies))  # the slide axis points down the leg; extension is up
    head = bodies[HEAD_BODY]
    return {"base": np.array(base), "top": np.array(top), "slide": np.array(axis),
            "head_pos": np.asarray(head["pos_w"], dtype=float), "head_quat": np.asarray(head["quat_w_wxyz"], dtype=float)}


def rpy_matrix(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """R = Rz(yaw) Ry(pitch) Rx(roll), robot frame (x forward, y left, z up). Positive pitch looks down."""
    cr, sr, cp, sp, cy, sy = np.cos(roll), np.sin(roll), np.cos(pitch), np.sin(pitch), np.cos(yaw), np.sin(yaw)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


class StewartNeck:
    """Leg extensions for head poses, and the reverse check that a pose is reachable."""

    def __init__(self, geo: dict | None = None):
        g = geo or geometry()
        self.base, self.top0 = g["base"], g["top"]
        self.pivot = self.top0.mean(0)
        self.rest_len = np.linalg.norm(self.top0 - self.base, axis=1)
        self.slide = g["slide"]
        self.head_pos, self.head_quat = g["head_pos"], g["head_quat"]

    def extensions(self, rotation: np.ndarray, rise: float = NEUTRAL_RISE_M, shift=(0.0, 0.0)) -> np.ndarray:
        """Leg extensions [m] (0 = fully retracted) for the head rotated by ``rotation`` (robot frame) about the
        centre of its top joints, raised by ``rise`` and moved by ``shift`` (x, y) from its lowest pose."""
        lift = self.slide.mean(0) / np.linalg.norm(self.slide.mean(0)) * rise
        top = self.pivot + lift + np.array([shift[0], shift[1], 0.0]) + (self.top0 - self.pivot) @ np.asarray(rotation).T
        return np.linalg.norm(top - self.base, axis=1) - self.rest_len

    def screw_targets(self, rotation: np.ndarray, rise: float = NEUTRAL_RISE_M) -> np.ndarray:
        """The six ``head_LeadScrew`` joint targets [m] (the USD's sign: extension is negative)."""
        return -self.extensions(rotation, rise)

    def reachable(self, ext: np.ndarray) -> bool:
        return bool(np.all(ext >= MARGIN_M) and np.all(ext <= STROKE_M - MARGIN_M))

    def limit(self, roll: float, pitch: float, yaw: float, rise: float = NEUTRAL_RISE_M) -> tuple[np.ndarray, float]:
        """Extensions for the pose, scaled back toward level (same direction) until every leg is inside its stroke.
        Returns (extensions, the fraction of the asked rotation that was kept)."""
        lo, hi = 0.0, 1.0
        ext = self.extensions(rpy_matrix(roll, pitch, yaw), rise)
        if self.reachable(ext):
            return ext, 1.0
        for _ in range(24):
            mid = (lo + hi) / 2
            if self.reachable(self.extensions(rpy_matrix(roll * mid, pitch * mid, yaw * mid), rise)):
                lo = mid
            else:
                hi = mid
        return self.extensions(rpy_matrix(roll * lo, pitch * lo, yaw * lo), rise), lo
