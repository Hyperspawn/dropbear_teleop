"""CPU tests of handheld demonstrations (``dropbear_teleop.teleop.handheld``, ``tools/handheld_capture.py``) on
synthetic Quest packets: episodes from A/X, retargeting through the clutch, IK and limiter, reachability, the dataset."""
from __future__ import annotations

import importlib.util
import json
import math

import numpy as np
import pytest

import sdk_test_paths  # noqa: F401  (adds source/ and third_party/pydeps)

from dropbear_teleop.teleop.arm_ik import DropbearArmIK  # noqa: E402
from dropbear_teleop.teleop.frames import T_OPENXR_ROBOT, T_ROBOT_OPENXR, xr_flat  # noqa: E402
from dropbear_teleop.teleop.handheld import (  # noqa: E402
    STATE_NAMES, HandheldLog, episode_spans, episode_summary, retarget_episode, start_q, write_dataset,
)
from dropbear_teleop.teleop.quest import BUTTONS, RX_LEN  # noqa: E402

FPS = 50.0
N_BUTTONS = len(BUTTONS)


def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def pose(p, r=None) -> np.ndarray:
    m = np.eye(4)
    m[:3, 3] = p
    if r is not None:
        m[:3, :3] = r
    return m


def packet(head, left, right, a_press=False, trigger=(0.0, 0.0), sticks=False) -> np.ndarray:
    """A page packet from robot-basis poses (``None`` = no pose)."""
    pkt = np.full(RX_LEN, np.nan)
    for k, m in enumerate((head, left, right)):
        if m is not None:
            pkt[16 * k:16 * k + 16] = xr_flat(T_OPENXR_ROBOT @ m @ T_ROBOT_OPENXR)
    for j in range(2):
        b = np.zeros(N_BUTTONS)
        b[BUTTONS.index("trigger")] = trigger[j]
        b[BUTTONS.index("a")] = 1.0 if a_press and j == 1 else 0.0
        b[BUTTONS.index("stick")] = 1.0 if sticks else 0.0
        pkt[48 + N_BUTTONS * j:48 + N_BUTTONS * (j + 1)] = b
    return pkt


def demo_log(yaw: float = 0.0, amp: float = 0.03, frames: int = 100, lose_left=None, offset=(0.0, 0.0)) -> HandheldLog:
    """An operator at ``offset`` facing ``yaw``: A at row 2, ``frames`` rows of both hands moving on a small circle in
    front of them (``amp`` [m]), A again. ``lose_left`` = (start, end) rows of the episode without the left controller."""
    rz = rot_z(yaw)
    base = np.array([offset[0], offset[1], 0.0])
    head = pose(base + rz @ [0.0, 0.0, 1.6], rz)
    log = HandheldLog.empty()
    rows = [("idle", 0)] * 2 + [("press", 0)] + [("move", k) for k in range(frames)] + [("press", frames)] + [("idle", 0)] * 3
    for i, (kind, k) in enumerate(rows):
        ph = 2 * math.pi * k / frames
        d = amp * np.array([math.sin(ph), 1 - math.cos(ph), 0.5 * math.sin(2 * ph)])
        hands = []
        for side, y in (("left", 0.2), ("right", -0.2)):
            p = base + rz @ (np.array([0.35, y, 1.1]) + (d * [1, 1 if side == "left" else -1, 1]))
            hands.append(pose(p, rz))
        if lose_left and kind == "move" and lose_left[0] <= k < lose_left[1]:
            hands[0] = None
        trig = (1.0 if kind == "move" and k > frames // 2 else 0.0, 0.0)
        log.add(i / FPS, packet(head, hands[0], hands[1], a_press=kind == "press", trigger=trig), fresh=True)
    return log


@pytest.fixture(scope="module")
def ik():
    return DropbearArmIK(tool_m=0.20)


def test_a_or_x_presses_make_one_episode():
    raw = demo_log(frames=60).arrays()
    assert episode_spans(raw) == [(3, 63)]


def test_held_button_is_one_press_and_short_spans_are_dropped():
    log = HandheldLog.empty()
    seq = [False, True, True, True, False, False, True, False] + [False] * 20 + [True, False]
    for i, p in enumerate(seq):
        log.add(i / FPS, packet(None, None, None, a_press=p), fresh=True)
    raw = log.arrays()
    # press at 1 (held to 3) opens, press at 6 closes after 5 rows: too short; press at 28 opens a span to the end
    assert episode_spans(raw, min_frames=10) == []
    assert episode_spans(raw, min_frames=1) == [(2, 6), (29, 30)]


def test_small_motion_is_reachable_and_starts_with_the_hands_in_front(ik):
    raw = demo_log().arrays()
    arr = retarget_episode(raw, episode_spans(raw)[0], ik, fps=FPS)
    # engaging does not move the arm (only the IK posture term nudges the redundant joints, a few mrad)
    assert np.allclose(arr["q_cmd"][0], start_q(ik), atol=5e-3)
    assert arr["tracked"].all()
    assert arr["reachable"].all()
    s = episode_summary(arr, FPS, 0.01)
    assert s["left"]["reachable_frac"] == 1.0 and s["right"]["reachable_frac"] == 1.0
    assert s["left"]["pos_err_mm_max"] < 5.0
    # the hands moved, so the arms moved
    assert np.ptp(arr["q_cmd"], axis=0).max() > 0.02


def test_where_the_operator_stands_and_faces_does_not_matter(ik):
    a = demo_log(yaw=0.0).arrays()
    b = demo_log(yaw=1.1, offset=(2.0, -1.0)).arrays()
    qa = retarget_episode(a, episode_spans(a)[0], ik, fps=FPS)["q_cmd"]
    qb = retarget_episode(b, episode_spans(b)[0], ik, fps=FPS)["q_cmd"]
    assert np.allclose(qa, qb, atol=1e-3)


def test_motion_beyond_the_arms_is_flagged(ik):
    raw = demo_log(amp=0.6).arrays()
    arr = retarget_episode(raw, episode_spans(raw)[0], ik, fps=FPS)
    s = episode_summary(arr, FPS, 0.01)
    assert s["left"]["reachable_frac"] < 0.9
    assert s["left"]["pos_err_mm_max"] > 50.0


def test_lost_controller_holds_that_arm_and_carries_on_without_a_jump(ik):
    raw = demo_log(lose_left=(30, 50)).arrays()
    arr = retarget_episode(raw, episode_spans(raw)[0], ik, fps=FPS)
    assert not arr["tracked"][30:50, 0].any() and arr["tracked"][30:50, 1].all()
    held = arr["q_ik"][30:50, :5]
    assert np.allclose(held, held[0], atol=1e-9)  # the IK holds the left arm while the controller is gone
    steps = np.abs(np.diff(arr["q_cmd"][:, :5], axis=0)).max()
    assert steps <= 4.0 / FPS + 1e-9  # never faster than the limiter allows, also when it comes back


def test_trigger_is_the_gripper(ik):
    raw = demo_log().arrays()
    arr = retarget_episode(raw, episode_spans(raw)[0], ik, fps=FPS)
    assert arr["gripper"][10, 0] == 0.0 and arr["gripper"][-1, 0] == 1.0
    assert (arr["gripper"][:, 1] == 0.0).all()


def test_dataset_layout(tmp_path, ik):
    raw = demo_log(frames=40).arrays()
    spans = episode_spans(raw)
    eps = [retarget_episode(raw, sp, ik, fps=FPS) for sp in spans + spans]
    written = write_dataset(tmp_path, eps, FPS, "wave", {"note": "test"})
    assert written["episodes"] == 2 and written["frames"] == 80
    info = json.loads((tmp_path / "meta" / "info.json").read_text())
    assert info["total_frames"] == 80 and info["features"]["observation.state"]["names"] == STATE_NAMES
    lines = (tmp_path / "meta" / "episodes.jsonl").read_text().splitlines()
    assert [json.loads(x)["length"] for x in lines] == [40, 40]
    assert len((tmp_path / "meta" / "episodes_stats.jsonl").read_text().splitlines()) == 2
    d = np.load(tmp_path / "extras" / "episode_000001.npz")
    state, action = d["observation__state"], d["action"]
    assert state.shape == (40, 12)
    assert np.array_equal(action[:-1], state[1:]) and np.array_equal(action[-1], state[-1])


def test_raw_log_round_trip(tmp_path):
    log = demo_log(frames=20)
    back = HandheldLog.load(log.save(tmp_path / "raw.npz"))
    for k, v in log.arrays().items():
        assert np.array_equal(back[k], v, equal_nan=True) if v.dtype.kind == "f" else np.array_equal(back[k], v)


def _capture_tool():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "tools" / "handheld_capture.py"
    spec = importlib.util.spec_from_file_location("handheld_capture", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_capture_stops_on_both_sticks_and_reports_episodes(tmp_path, ik):
    tool = _capture_tool()
    src = demo_log(frames=30)
    raw = src.arrays()
    # replay the synthetic log's packets, then both sticks
    feed = []
    for i in range(len(src)):
        feed.append(packet(raw["head"][i], raw["hands"][i, 0], raw["hands"][i, 1],
                           a_press=raw["buttons"][i, 1, BUTTONS.index("a")] > 0.5))
    feed.append(packet(None, None, None, sticks=True))
    it = iter(feed)
    clock = {"t": 0.0}

    def now():
        return clock["t"]

    def sleep(s):
        clock["t"] += s

    said = []
    log = HandheldLog.empty()
    why = tool.capture(lambda: (next(it), True), log, FPS, clock=now, sleep=sleep, say=lambda m, **_: said.append(m))
    assert why == "sticks"
    assert len(log) == len(feed)
    assert sum("started" in m for m in said) == 1 and sum("stopped" in m for m in said) == 1
    out = tool.retarget_and_write(log.arrays(), tmp_path, FPS, "test", 1.0, 0.20, 0.01, say=lambda m, **_: said.append(m))
    assert out["episodes"] == 1 and out["frames"] == 30
    assert any("100% reachable" in m for m in said)


def test_capture_stops_after_max_s():
    tool = _capture_tool()
    clock = {"t": 0.0}

    def sleep(s):
        clock["t"] += s

    log = HandheldLog.empty()
    why = tool.capture(lambda: (packet(None, None, None), False), log, FPS, max_s=1.0, clock=lambda: clock["t"],
                       sleep=sleep, say=lambda *a, **k: None)
    assert why == "time" and abs(len(log) - FPS) <= 1
