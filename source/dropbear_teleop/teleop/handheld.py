"""Handheld demonstrations: Quest 3 controllers in your hands, no robot, Dropbear arm motion out.

A person holds the controllers (later: each one clipped to a printed handheld gripper, UMI style, the trigger closing it)
and does the task. ``tools/handheld_capture.py`` serves the same Quest page as live teleop, starts no simulator, and logs
the raw head and controller poses and buttons. A or X starts and stops an episode. This module turns each episode into
Dropbear arm motion offline, with the same pieces live teleop uses, so a demo and a live session give the same motion:

* :class:`.quest.ClutchMapping`: the hand's motion since the episode started, seen in the direction the operator faced
  when it started, added to the arm's start pose (hands in front, :data:`FORWARD_LEFT`). Scale 1.0 and the 0.20 m tool point, like the Quest path.
* :class:`.arm_ik.DropbearArmIK` per frame, warm started.
* :class:`.quest.JointLimiter` (4 rad/s, 30 rad/s^2), so the command is one the arms could have followed.

A controller lost for a while holds that arm; when it comes back the arm carries on from where it stopped, as a re-grip
does live. The trigger is logged per hand as ``gripper`` (0 open .. 1 closed). Dropbear has no hands yet, so it is data
for later, not a command.

Output is a LeRobot-v2.1-like dataset, one episode per A/X span, in the layout of :mod:`.recorder`:
``observation.state`` = commanded arm angles (10, semantic) + gripper (2) at frame t, ``action`` = the same at t + 1
(the last frame repeats). There is no measured state: no robot ran. Each frame also says whether Dropbear could reach the
hand (IK position error under ``reach_tol_m``), so a demo that asks for more than the arms can do shows up before anyone
trains on it.

Not verified with a headset: the capture tool is new, and the page itself is the live teleop page (tried on a real
Quest 3 on 2026-11-06). The retargeting is tested on synthetic logs (``tests/test_handheld.py``).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .arm_ik import ARM_SEMANTIC_NAMES, MIRROR_SIGN
from .frames import to_robot_basis, xr_matrix
from .quest import BUTTONS, RX_LEN, ClutchMapping, JointLimiter

SIDES = ("left", "right")
STATE_NAMES = list(ARM_SEMANTIC_NAMES["left"] + ARM_SEMANTIC_NAMES["right"]) + ["left_gripper", "right_gripper"]
POSE7 = ["x", "y", "z", "qw", "qx", "qy", "qz"]
B_TRIGGER, B_EPISODE, B_STICK = BUTTONS.index("trigger"), BUTTONS.index("a"), BUTTONS.index("stick")
PRESS = 0.5
FORWARD_LEFT = (-0.7, 0.15, 0.0, 0.0, 0.0)
"""Where each episode starts, left arm semantic (right mirrored): ``tools/teleop_arm.py``'s ``forward`` reference, upper
arm 40 deg forward, forearm forward. Hands in front, well inside the arm's thin reachable shell. From the standing rest
(straight arm) a few cm of hand motion already leaves the shell."""


def start_q(ik, start: str = "forward") -> np.ndarray:
    """Semantic arm angles (10) an episode starts from: ``"forward"`` (:data:`FORWARD_LEFT`) or ``"rest"``."""
    if start == "rest":
        return ik.rest_q()
    if start != "forward":
        raise ValueError(f"start must be 'forward' or 'rest', got {start!r}")
    q = np.asarray(FORWARD_LEFT, dtype=float)
    return np.concatenate([ik.chains["left"].clip(q), ik.chains["right"].clip(q * MIRROR_SIGN)])


@dataclass
class HandheldLog:
    """Raw capture, one row per poll. Poses are 4x4 in the robot basis (x forward, y left, z up), XR world frame; NaN
    where the page had no pose. ``buttons`` is (2, len(BUTTONS)): left then right controller."""

    t: list
    head: list
    hands: list
    buttons: list
    fresh: list

    @classmethod
    def empty(cls) -> "HandheldLog":
        return cls([], [], [], [], [])

    def __len__(self) -> int:
        return len(self.t)

    def add(self, t: float, pkt, fresh: bool) -> None:
        """One page packet (``RX_LEN`` floats, the layout in :mod:`.quest`)."""
        pkt = np.asarray(pkt, dtype=float)
        if pkt.shape != (RX_LEN,):
            raise ValueError(f"packet has {pkt.size} values, expected {RX_LEN}")

        def pose(flat):
            return to_robot_basis(xr_matrix(flat)) if np.all(np.isfinite(flat)) else np.full((4, 4), np.nan)

        n = len(BUTTONS)
        self.t.append(float(t))
        self.head.append(pose(pkt[:16]))
        self.hands.append(np.stack([pose(pkt[16:32]), pose(pkt[32:48])]))
        self.buttons.append(np.stack([pkt[48:48 + n], pkt[48 + n:48 + 2 * n]]))
        self.fresh.append(bool(fresh))

    def arrays(self) -> dict[str, np.ndarray]:
        n = len(self)
        return {"t": np.asarray(self.t, dtype=float),
                "head": np.asarray(self.head, dtype=float).reshape(n, 4, 4),
                "hands": np.asarray(self.hands, dtype=float).reshape(n, 2, 4, 4),
                "buttons": np.asarray(self.buttons, dtype=float).reshape(n, 2, len(BUTTONS)),
                "fresh": np.asarray(self.fresh, dtype=bool)}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(path, buttons_names=np.array(BUTTONS), **self.arrays())
        return path

    @classmethod
    def load(cls, path: str | Path) -> dict[str, np.ndarray]:
        d = np.load(path, allow_pickle=False)
        return {k: d[k] for k in ("t", "head", "hands", "buttons", "fresh")}


def stop_pressed(buttons: np.ndarray) -> bool:
    """Both thumbsticks pressed in (the live teleop stop)."""
    return bool(buttons[0, B_STICK] > PRESS and buttons[1, B_STICK] > PRESS)


def episode_spans(log: dict, min_frames: int = 10) -> list[tuple[int, int]]:
    """(start, end) row spans, end exclusive: each press of A or X (either controller) starts or ends an episode. One
    still open when the log ends runs to the end. Spans shorter than ``min_frames`` are dropped (a double press)."""
    pressed = np.nan_to_num(log["buttons"][:, :, B_EPISODE], nan=0.0).max(axis=1) > PRESS
    edges = np.flatnonzero(pressed & ~np.concatenate([[False], pressed[:-1]]))
    spans, start = [], None
    for i in edges:
        if start is None:
            start = int(i) + 1
        else:
            spans.append((start, int(i)))
            start = None
    if start is not None:
        spans.append((start, len(pressed)))
    return [(a, b) for a, b in spans if b - a >= min_frames]


def facing_yaw(head: np.ndarray) -> float:
    """Yaw of where the head looks (robot basis: x forward), about up."""
    return float(math.atan2(head[1, 0], head[0, 0]))


def pose7(t: np.ndarray) -> np.ndarray:
    """4x4 -> (x, y, z, qw, qx, qy, qz); NaN for a NaN pose."""
    if not np.all(np.isfinite(t)):
        return np.full(7, np.nan)
    from dropbear_teleop.motion.rotations import matrix_to_quat

    return np.concatenate([t[:3, 3], matrix_to_quat(t[:3, :3])])


def retarget_episode(log: dict, span: tuple[int, int], ik, fps: float = 50.0, scale: float = 1.0,
                     v_max: float = 4.0, a_max: float = 30.0, reach_tol_m: float = 0.01, start: str = "forward"
                     ) -> dict[str, np.ndarray]:
    """Dropbear arm motion for one episode of a :class:`HandheldLog` (see the module doc). ``ik`` is a
    :class:`.arm_ik.DropbearArmIK` (built with ``tool_m=0.20`` for the Quest tool point). The arms start each episode
    at :func:`start_q`."""
    i0, i1 = span
    n = i1 - i0
    head, hands, buttons, fresh = log["head"][i0:i1], log["hands"][i0:i1], log["buttons"][i0:i1], log["fresh"][i0:i1]
    q0 = start_q(ik, start)
    ik.reset(q0)
    q_cmd = q0.copy()
    limiter = JointLimiter(v_max, a_max, 1.0 / fps, n=10)
    clutch = ClutchMapping(scale)
    yaw = None
    grip = np.zeros(2)
    out = {k: [] for k in ("q_cmd", "q_ik", "gripper", "target", "pos_err", "rot_err", "tracked", "at_limit", "hand",
                           "head")}
    for k in range(n):
        if yaw is None and fresh[k] and np.all(np.isfinite(head[k])):
            yaw = facing_yaw(head[k])  # the operator's facing when the episode starts sets "forward" for the robot
        targets = {}
        for j, side in enumerate(SIDES):
            hand = hands[k, j]
            ok = yaw is not None and fresh[k] and np.all(np.isfinite(hand))
            if not ok:
                clutch.release(side)
                targets[side] = None
                continue
            if not clutch.engaged(side):
                wrist_now = ik.fk(side, q_cmd[:5] if side == "left" else q_cmd[5:])
                clutch.engage(side, hand, yaw, wrist_now)
            targets[side] = clutch.target(side, hand)
            trig = buttons[k, j, B_TRIGGER]
            if np.isfinite(trig):
                grip[j] = float(np.clip(trig, 0.0, 1.0))
        res = ik.solve(targets["left"], targets["right"])
        q_cmd = limiter.step(q_cmd, res.q_sem)
        out["q_cmd"].append(q_cmd.copy())
        out["q_ik"].append(res.q_sem.copy())
        out["gripper"].append(grip.copy())
        out["target"].append(np.stack([pose7(targets[s]) if targets[s] is not None else np.full(7, np.nan)
                                       for s in SIDES]))
        out["pos_err"].append([res.arms[s].pos_err_m if targets[s] is not None else np.nan for s in SIDES])
        out["rot_err"].append([res.arms[s].rot_err_rad if targets[s] is not None else np.nan for s in SIDES])
        out["tracked"].append([targets[s] is not None for s in SIDES])
        out["at_limit"].append([bool(np.any(res.arms[s].at_limit)) for s in SIDES])
        out["hand"].append(np.stack([pose7(hands[k, j]) for j in range(2)]))
        out["head"].append(pose7(head[k]))
    arr = {k: np.asarray(v, dtype=float) for k, v in out.items()}
    arr["tracked"] = arr["tracked"].astype(bool)
    arr["reachable"] = arr["tracked"] & (np.nan_to_num(arr["pos_err"], nan=np.inf) <= reach_tol_m)
    arr["t"] = log["t"][i0:i1] - log["t"][i0]
    return arr


def episode_summary(arr: dict, fps: float, reach_tol_m: float) -> dict:
    n = len(arr["t"])
    out: dict = {"frames": n, "seconds": round(n / fps, 2), "reach_tol_mm": 1e3 * reach_tol_m}
    for j, side in enumerate(SIDES):
        tr = arr["tracked"][:, j]
        e = arr["pos_err"][tr, j]
        out[side] = {
            "tracked_frames": int(tr.sum()),
            "reachable_frac": round(float(arr["reachable"][tr, j].mean()), 3) if tr.any() else None,
            "pos_err_mm_p95": round(1e3 * float(np.percentile(e, 95)), 1) if tr.any() else None,
            "pos_err_mm_max": round(1e3 * float(e.max()), 1) if tr.any() else None,
            "frames_at_joint_limit": int(arr["at_limit"][tr, j].sum()),
            "gripper_closed_frac": round(float((arr["gripper"][:, j] > 0.5).mean()), 3),
        }
    return out


def _columns(arr: dict) -> dict[str, np.ndarray]:
    state = np.concatenate([arr["q_cmd"], arr["gripper"]], axis=1)
    action = np.concatenate([state[1:], state[-1:]], axis=0)
    n = len(state)
    return {
        "observation.state": state, "action": action,
        "action.ik_q": arr["q_ik"],
        "target.left_wrist": arr["target"][:, 0], "target.right_wrist": arr["target"][:, 1],
        "ik.pos_err_m": arr["pos_err"], "ik.rot_err_rad": arr["rot_err"],
        "handheld.reachable": arr["reachable"].astype(float), "handheld.tracked": arr["tracked"].astype(float),
        "raw.left_hand": arr["hand"][:, 0], "raw.right_hand": arr["hand"][:, 1], "raw.head": arr["head"],
        "time.wall_s": arr["t"].reshape(n, 1),
    }


COLUMN_DOCS = {
    "observation.state": "commanded semantic arm angles (10) + gripper left/right (0 open .. 1 closed) at frame t",
    "action": "observation.state at frame t + 1 (the last frame repeats)",
    "action.ik_q": "IK solution before the joint limiter (semantic) [rad]",
    "target.left_wrist": "tool-point target, torso frame, xyz + quat wxyz",
    "target.right_wrist": "tool-point target, torso frame, xyz + quat wxyz",
    "ik.pos_err_m": "IK position residual, left/right [m] (NaN: hand not tracked)",
    "ik.rot_err_rad": "IK orientation residual, left/right [rad]",
    "handheld.reachable": "1 where Dropbear reaches the hand within reach_tol_m, left/right",
    "handheld.tracked": "1 where the controller had a pose, left/right",
    "raw.left_hand": "controller pose, robot basis, XR world, xyz + quat wxyz",
    "raw.right_hand": "controller pose, robot basis, XR world, xyz + quat wxyz",
    "raw.head": "headset pose, robot basis, XR world, xyz + quat wxyz",
    "time.wall_s": "capture clock since the episode started [s]",
}


def write_dataset(root: str | Path, episodes: list[dict], fps: float, task: str, session_meta: dict) -> dict:
    """Write the LeRobot-v2.1-like dataset (see the module doc). ``episodes`` are :func:`retarget_episode` outputs."""
    root = Path(root)
    meta = root / "meta"
    meta.mkdir(parents=True, exist_ok=True)
    (root / "extras").mkdir(parents=True, exist_ok=True)
    written: dict = {"root": str(root), "parquet": []}
    ep_lines, stat_lines, all_cols, index0 = [], [], [], 0
    try:
        import pyarrow as pa
        import pyarrow.parquet as pq
    except ImportError:
        pa = pq = None
        written["note"] = "pyarrow not installed: parquet skipped (the npz files have every column)"
    for e, arr in enumerate(episodes):
        cols = _columns(arr)
        n = len(cols["observation.state"])
        all_cols.append(cols)
        np.savez_compressed(root / "extras" / f"episode_{e:06d}.npz", state_names=np.array(STATE_NAMES),
                            **{k.replace(".", "__"): v for k, v in cols.items()})
        idx = {"timestamp": (np.arange(n) / fps).astype(np.float32), "frame_index": np.arange(n, dtype=np.int64),
               "episode_index": np.full(n, e, dtype=np.int64), "index": index0 + np.arange(n, dtype=np.int64),
               "task_index": np.zeros(n, dtype=np.int64)}
        if pa is not None:
            table = {k: pa.array(v) for k, v in idx.items()}
            for k, v in cols.items():
                v = np.asarray(v).reshape(n, -1)
                table[k] = pa.array(v[:, 0].astype(np.float64)) if v.shape[1] == 1 else \
                    pa.array(v.astype(np.float32).tolist(), pa.list_(pa.float32()))
            path = root / "data" / "chunk-000" / f"episode_{e:06d}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.table(table), path)
            written["parquet"].append(str(path))
        ep_lines.append(json.dumps({"episode_index": e, "tasks": [task], "length": n}))
        stats = {}
        for k, v in {**cols, **{k: np.asarray(v, dtype=float) for k, v in idx.items()}}.items():
            v = np.asarray(v, dtype=float).reshape(n, -1)
            with np.errstate(all="ignore"):
                stats[k] = {"min": np.nanmin(v, 0).tolist(), "max": np.nanmax(v, 0).tolist(),
                            "mean": np.nanmean(v, 0).tolist(), "std": np.nanstd(v, 0).tolist(), "count": [int(n)]}
        stat_lines.append(json.dumps({"episode_index": e, "stats": stats}))
        index0 += n
    width = {k: int(np.asarray(v).reshape(len(v), -1).shape[1]) for k, v in (all_cols[0].items() if all_cols else [])}
    features = {k: {"dtype": "float64" if width[k] == 1 else "float32", "shape": [width[k]],
                    "names": STATE_NAMES if k in ("observation.state", "action") else POSE7 if "wrist" in k or
                    k.startswith("raw.") else None, "description": COLUMN_DOCS[k]}
                for k, v in (all_cols[0].items() if all_cols else [])}
    for k in ("timestamp", "frame_index", "episode_index", "index", "task_index"):
        features[k] = {"dtype": "float32" if k == "timestamp" else "int64", "shape": [1], "names": None}
    info = {
        "codebase_version": "v2.1", "robot_type": "dropbear_arms_handheld_demo", "total_episodes": len(episodes),
        "total_frames": index0, "total_tasks": 1, "total_videos": 0, "total_chunks": 1, "chunks_size": 1000,
        "fps": fps, "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet", "video_path": None,
        "features": features,
        "notes": "Handheld demonstrations retargeted to Dropbear's arms (no robot ran): observation.state is the "
                 "commanded arm motion, not a measurement. No camera stream yet.",
    }
    (meta / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    (meta / "episodes.jsonl").write_text("".join(x + "\n" for x in ep_lines), encoding="utf-8")
    (meta / "tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": task}) + "\n", encoding="utf-8")
    (meta / "episodes_stats.jsonl").write_text("".join(x + "\n" for x in stat_lines), encoding="utf-8")
    if all_cols:
        stats = {}
        for k in ("observation.state", "action"):
            v = np.concatenate([c[k] for c in all_cols])
            stats[k] = {"mean": v.mean(0).tolist(), "std": v.std(0).tolist(), "min": v.min(0).tolist(),
                        "max": v.max(0).tolist(), "q01": np.quantile(v, 0.01, axis=0).tolist(),
                        "q99": np.quantile(v, 0.99, axis=0).tolist()}
        (meta / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
    (meta / "handheld_session.json").write_text(json.dumps(session_meta, indent=1, default=str) + "\n", encoding="utf-8")
    written["episodes"] = len(episodes)
    written["frames"] = index0
    return written
