"""Drive the simulated neck with the Stewart inverse kinematics and measure the head: does it go where the maths says?

    .venv-newton/Scripts/python.exe tools/check_neck.py               (CPU, about a minute)

Prints, for a few head poses, what was asked, what the simulated head did, how far each lead screw is from its target and
how much the loop-closing joints are stretched. With the neck fix (``newton_sim.usd_fixes``) the head should land within
about 2 degrees; ``DROPBEAR_AUTHORED_NECK=1`` shows the authored, locked neck for comparison.
"""
import os
import sys
import time
from pathlib import Path

ROOT = str(Path(__file__).resolve().parents[1])
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
sys.path[:0] = [ROOT + "/source"]
import numpy as np  # noqa: E402

from dropbear_teleop.motion.rotations import quat_to_matrix  # noqa: E402
from dropbear_teleop.newton_sim.plant import DropbearNewtonPlant, PlantConfig  # noqa: E402
from dropbear_teleop.sdk import motors  # noqa: E402
from dropbear_teleop.teleop.neck import HEAD_BODY, StewartNeck, rpy_matrix  # noqa: E402


def rpy_of(r):
    pitch = -np.arcsin(np.clip(r[2, 0], -1, 1))
    return np.degrees([np.arctan2(r[2, 1], r[2, 2]), pitch, np.arctan2(r[1, 0], r[0, 0])])


cfg = PlantConfig(fixed_base=True, device="cpu", mujoco_cpu=True, use_cuda_graph=False, extra_bodies=(HEAD_BODY,))
t0 = time.time()
plant = DropbearNewtonPlant(cfg, log=lambda m: None)
print(f"built in {time.time() - t0:.0f} s", flush=True)
n = motors.NUM_MOTORS
plant.set_motor_command(np.zeros(n), np.zeros(n), np.zeros(n), np.zeros(n), np.asarray(motors.DEFAULT_KD, float), np.ones(n, np.int32))
neck = StewartNeck()


def settle(targets, seconds):
    plant.set_neck_targets(targets)
    for _ in range(int(seconds / cfg.tick_dt)):
        plant.step()
    r = plant.readout()
    return r


r = settle(neck.screw_targets(np.eye(3)), 1.5)
R0, p0 = quat_to_matrix(r.body_quat_wxyz[0]), r.body_pos_w[0].copy()
print("neutral: neck q mm", np.round(r.neck_q * 1000, 2), "targets", np.round(neck.screw_targets(np.eye(3)) * 1000, 2),
      "closure residual max mm", round(float(plant.closure_residuals_m().max()) * 1000, 2), flush=True)
for name, rpy in [("yaw +20", (0, 0, 20)), ("yaw -20", (0, 0, -20)), ("pitch +15 (down)", (0, 15, 0)), ("pitch -10 (up)", (0, -10, 0)),
                  ("roll +10", (10, 0, 0)), ("roll -10", (-10, 0, 0)), ("look down-left", (0, 12, 25))]:
    R = rpy_matrix(*np.radians(rpy))
    tg = neck.screw_targets(R)
    r = settle(tg, 1.0)
    Rr = quat_to_matrix(r.body_quat_wxyz[0]) @ R0.T
    got = rpy_of(Rr)
    err = np.degrees(np.arccos(np.clip((np.trace(Rr @ R.T) - 1) / 2, -1, 1)))
    print(f"{name:18s} asked {rpy} got {np.round(got, 1)}  error {err:.1f} deg | screw err mm {np.round((r.neck_q - tg) * 1000, 2)} | "
          f"closure {float(plant.closure_residuals_m().max()) * 1000:.1f} mm", flush=True)
