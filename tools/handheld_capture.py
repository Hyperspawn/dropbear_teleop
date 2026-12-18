"""Handheld demonstrations with a Quest 3: no robot, no simulator. Arm motion for Dropbear comes out the other end.

Serves the Quest teleop page (``tools/quest_web``), maps the headset's ``localhost:8012`` to this PC through adb like
``tools/quest_session.py``, and logs head and controller poses and buttons at ``--fps``. Then each episode is retargeted
to Dropbear's arms offline (``dropbear_teleop.teleop.handheld``) and written as a LeRobot-v2.1-like dataset.

    .venv-teleop/Scripts/python.exe tools/handheld_capture.py --name cups --task "move the cup to the plate"
    .venv-teleop/Scripts/python.exe tools/handheld_capture.py --from-log data/handheld/<session>/raw.npz   # retarget again

In the headset: open http://localhost:8012, press "Enter passthrough". The robot on the page stands still; ignore it.
Stand where you would want the robot to stand. **A or X starts an episode, A or X again ends it.** The direction you face
when an episode starts is the robot's forward. The trigger is the gripper (logged, Dropbear has no hands yet). Press
both sticks in, or Ctrl-C here, to finish. Each episode's report says how much of it Dropbear's arms could reach.

Not verified with a headset (see docs/TELEOP.md, "Handheld demonstrations").
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "source")]

from dropbear_teleop.teleop.handheld import (  # noqa: E402
    B_EPISODE, PRESS, HandheldLog, episode_spans, episode_summary, retarget_episode, stop_pressed, write_dataset,
)
from dropbear_teleop.teleop.quest import BUTTONS  # noqa: E402


def capture(read, log: HandheldLog, fps: float, max_s: float = 0.0, clock=time.perf_counter, sleep=time.sleep,
            say=print) -> str:
    """Poll ``read() -> (packet, fresh)`` at ``fps`` into ``log`` until both sticks are pressed (returns ``"sticks"``),
    ``max_s`` passes (``"time"``) or Ctrl-C (``"interrupt"``). Prints each episode start and stop."""
    n = len(BUTTONS)
    t0 = clock()
    next_t = t0
    was_pressed, open_episode, episodes = False, False, 0
    try:
        while True:
            now = clock()
            if max_s and now - t0 >= max_s:
                return "time"
            pkt, fresh = read()
            log.add(now - t0, pkt, fresh)
            b = np.asarray(pkt[48:48 + 2 * n], dtype=float).reshape(2, n)
            if fresh and stop_pressed(b):
                return "sticks"
            pressed = bool(fresh and np.nan_to_num(b[:, B_EPISODE]).max() > PRESS)
            if pressed and not was_pressed:
                open_episode = not open_episode
                if open_episode:
                    episodes += 1
                    say(f"[handheld] episode {episodes} started at {now - t0:.1f} s", flush=True)
                else:
                    say(f"[handheld] episode {episodes} stopped at {now - t0:.1f} s", flush=True)
            was_pressed = pressed
            next_t += 1.0 / fps
            delay = next_t - clock()
            if delay > 0:
                sleep(delay)
            else:
                next_t = clock()
    except KeyboardInterrupt:
        return "interrupt"


def retarget_and_write(raw: dict, out: Path, fps: float, task: str, scale: float, tool_m: float, reach_tol_m: float,
                       calibration: str | None = None, extra_meta: dict | None = None, say=print) -> dict:
    from dropbear_teleop.teleop.arm_ik import DropbearArmIK

    ik = DropbearArmIK(calibration, tool_m=tool_m)
    spans = episode_spans(raw)
    episodes, summaries = [], []
    for k, span in enumerate(spans):
        arr = retarget_episode(raw, span, ik, fps=fps, scale=scale, reach_tol_m=reach_tol_m)
        s = episode_summary(arr, fps, reach_tol_m)
        episodes.append(arr)
        summaries.append(s)
        reach = ", ".join(f"{side} {s[side]['reachable_frac']:.0%} reachable (p95 {s[side]['pos_err_mm_p95']} mm)"
                          for side in ("left", "right") if s[side]["tracked_frames"])
        say(f"[handheld] episode {k}: {s['seconds']} s, {reach or 'no hand tracked'}", flush=True)
    meta = {"task": task, "fps": fps, "scale": scale, "tool_m": tool_m, "reach_tol_m": reach_tol_m,
            "calibration": str(ik.path), "spans": spans, "episodes": summaries, **(extra_meta or {})}
    written = write_dataset(out, episodes, fps, task, meta)
    if not spans:
        say("[handheld] no episodes: press A or X to start one and again to end it", flush=True)
    return written


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--name", default="demo", help="session name (data/handheld/<date>_<name>)")
    ap.add_argument("--task", default="handheld demonstration", help="task text stored with every episode")
    ap.add_argument("--port", type=int, default=8012)
    ap.add_argument("--fps", type=float, default=50.0)
    ap.add_argument("--stale-s", type=float, default=0.25, help="headset data older than this counts as no pose")
    ap.add_argument("--max-s", type=float, default=0.0, help="stop after this long (0 = until both sticks or Ctrl-C)")
    ap.add_argument("--wifi", action="store_true", help="cable plugged in: switch the headset to Wi-Fi, then unplug it")
    ap.add_argument("--scale", type=float, default=1.0, help="robot tool-point motion / your hand motion")
    ap.add_argument("--tool-m", type=float, default=0.20, help="IK target this far past the wrist (the Quest path's)")
    ap.add_argument("--reach-tol-mm", type=float, default=10.0, help="IK error under which a frame counts as reachable")
    ap.add_argument("--calibration", default=None)
    ap.add_argument("--from-log", default=None, help="retarget an existing raw.npz instead of capturing")
    a = ap.parse_args()

    if a.from_log:
        raw_path = Path(a.from_log)
        out = raw_path.parent
        raw = HandheldLog.load(raw_path)
        extra = {"raw": str(raw_path), "retargeted_at": dt.datetime.now().isoformat(timespec="seconds")}
    else:
        import multiprocessing as mp

        from dropbear_teleop.teleop.headset_link import HeadsetLink, find_adb
        from dropbear_teleop.teleop.quest import _serve, _Shared

        out = ROOT / "data" / "handheld" / f"{dt.datetime.now():%Y-%m-%d_%H-%M}_{a.name}"
        ctx = mp.get_context("spawn")
        shared = _Shared(ctx)
        ready = ctx.Event()
        cfg = {"host": "127.0.0.1", "port": a.port, "cert": None, "key": None, "state_hz": 10.0,
               "motor_profile": "hw_cem6", "supply_v": 30.0, "allow_mirror": False}
        proc = ctx.Process(target=_serve, args=(cfg, shared, ready), name="quest-page", daemon=True)
        proc.start()
        if not ready.wait(timeout=60.0) or not proc.is_alive():
            print("[handheld] the page server did not start", flush=True)
            return 1
        adb = find_adb()
        link = HeadsetLink(adb, a.port, ROOT / ".headset", prefer_wifi=a.wifi) if adb else None
        if link is None:
            print("[handheld] adb not found: the headset needs Android platform-tools", flush=True)
        else:
            link.ensure()
        print(f"[handheld] headset: open http://localhost:{a.port}, enter passthrough, A or X starts an episode; "
              "both sticks in to finish", flush=True)

        def read():
            with shared.meta.get_lock():
                pkt, stamp, packets = np.array(shared.rx[:]), shared.meta[0], shared.meta[1]
            return pkt, bool(packets > 0 and time.time() - stamp <= a.stale_s)

        log = HandheldLog.empty()
        why = capture(read, log, a.fps, a.max_s)
        proc.terminate()
        proc.join(timeout=3.0)
        raw_path = log.save(out / "raw.npz")
        print(f"[handheld] stopped ({why}); {len(log)} frames in {raw_path}", flush=True)
        raw = log.arrays()
        extra = {"raw": str(raw_path), "stopped_by": why, "captured_at": dt.datetime.now().isoformat(timespec="seconds")}

    written = retarget_and_write(raw, out, a.fps, a.task, a.scale, a.tool_m, a.reach_tol_mm / 1e3, a.calibration,
                                 extra)
    print(f"[handheld] {written['episodes']} episodes, {written['frames']} frames -> {out}", flush=True)
    if written.get("note"):
        print(f"[handheld] {written['note']}", flush=True)
    print(json.dumps({"dataset": str(out)}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
