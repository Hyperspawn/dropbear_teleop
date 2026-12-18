# dropbear_teleop

[Dropbear](https://github.com/Hyperspawn/Dropbear) › [Learning and control](https://github.com/Hyperspawn/dropbear-wbc) › **dropbear_teleop**

[![code: PolyForm Noncommercial](https://img.shields.io/badge/code-PolyForm%20Noncommercial%201.0-1f6feb)](LICENSE) [![assets: CC BY-NC-SA 4.0](https://img.shields.io/badge/assets-CC%20BY--NC--SA%204.0-8250df)](LICENSE-ASSETS)

Drive the arms of [Dropbear](https://hyperspawn.co), an open 3D-printed humanoid, with a Meta Quest 3. The robot stands in your
room through passthrough. Hold a grip and that arm follows your hand; let go and it stays. Every arm motor is shown live against
its datasheet, and every session is judged against the datasheets when it ends.

![Dropbear on the page, carapace on](docs/images/look_carapace.jpg)

**Status:** this runs in simulation, with models of the motors built into the robot. It has not been run on real motors yet.
The same motor log format is meant for the real CAN bridge, so the same gate will judge real motors.

Everything it needs is in this repository: code, calibration, the robot model (421 MB, through [Git LFS](https://git-lfs.com)) and
the page's 3D library. Only the pinned Python packages are installed from `requirements/`.

## Run it

Windows, Python 3.12, [uv](https://docs.astral.sh/uv/), Git LFS. Once:

```bash
git lfs install
git clone https://github.com/Hyperspawn/dropbear_teleop
cd dropbear_teleop
uv venv --python 3.12 .venv-newton
uv pip install --python .venv-newton/Scripts/python.exe -r requirements/newton-windows.txt
uv venv --python 3.12 .venv-teleop
uv pip install --python .venv-teleop/Scripts/python.exe -r requirements/teleop.txt
```

Headset, once: turn on developer mode (Meta Horizon phone app > your headset > Developer Mode), connect a USB-C data cable to the
PC, and allow USB debugging in the headset. You need `adb` (Android platform-tools; it is found on your PATH or in the Android SDK).

Then, every time:

```bash
.venv-teleop/Scripts/python.exe tools/quest_session.py
```

In the headset browser open `http://localhost:8012` and press **Enter passthrough**. The connection goes through adb (`adb reverse`), so
nothing on your PC listens on the network, no certificate is needed, and the headset needs no internet. The same address on the PC
shows the robot and the motors without a headset.

### No cable: Wi-Fi

Put the headset and the PC on the same Wi-Fi network. With the cable plugged in, once:

```bash
.venv-teleop/Scripts/python.exe tools/quest_session.py --wifi
```

When it says the headset is linked over Wi-Fi, unplug the cable and carry on. Later sessions use the plain command and find the headset
by themselves, until it reboots: then plug in and use `--wifi` again. If the link drops, the session puts it back by itself.

- **How good is the link?** The motor panel shows the round trip, and the session reports round trips and dropouts when it stops. A gap
  over 0.25 s holds the arms; they carry on from where they stopped when data returns. `--stale-s` changes that limit.
- **What is exposed?** Nothing on the PC: the page still listens on this PC only. Until it reboots the headset listens for adb on the
  network. Only PCs you already allowed can use that, but the traffic is not encrypted. `adb usb` turns it off.
- **It cannot reach the headset?** Some shared networks block devices from seeing each other. A phone hotspot both join gets around that.

## Controls

| Control | What it does |
|---|---|
| Hold a grip | That arm follows your hand, from where the arm is now. Let go and it stays. This is also the dead-man switch. |
| Stand in front of the robot | It mirrors you: the arm on your side follows, and reaching toward it reaches toward you. `--no-mirror` turns this off. |
| Left stick / right stick | Move / turn the robot in the room, while no grip is held |
| B or Y | Both arms go back to the rest pose and the head levels, then they stay. Grip again to carry on from there: use it when an arm has drifted away from your hand. |
| Your head | The robot's head follows it through the neck (copying you from behind, mirroring you from the front), within about 40 deg of turn, 24 deg down, 12 up and 14 of roll. The **left trigger** switches this on and off. |
| A | Show or hide the motors panel |
| X | Show or hide the carapace (the body shells); without it you see the bare hardware |
| Both sticks pressed in | Stop. The arms go home and the gate runs. |

The ball at each hand is the tracked point: grey idle, green following, red out of reach (let go and re-grip). A lost controller or
headset data older than 0.25 s holds the arm. Only one page drives at a time.

## What you see

The robot in black: the Mk.13 carapace from the shell project (piano-black shells, titanium keel and cuffs, ivory light lines), the
fitted hands, and the hardware under it finished by kind of part (printed structure, black-anodised extrusion, motors, steel). A thin
ring at every arm motor's joint is that motor's torque gauge: the ring is its peak torque, the bright arc is the torque now, a tick marks
rated and another the most so far; the arc turns ochre above rated and vermilion at a limit. The left controller carries a small
readout (what is following, the link, the motors' state). The colours follow the Hyperspawn platform: warm near-black, mineral grey,
ivory type, and colour only where it means something.

The page is split so the robot can live elsewhere (the Hyperspawn web platform): `tools/quest_web/app/robot.js` is Dropbear as a three.js
object (models, carapace, gauges), `stage.js` the studio, `hud.js` the readouts, `main.js` the teleop. `tools/build_look.py` rebuilds the
two models from the CAD and the carapace build.

## The neck

The head sits on a Stewart platform: six legs, each a NEMA 17 stepper turning a 2 mm-pitch lead screw, with a universal
joint at each end ([Dropbear-Neck-Assembly](https://github.com/Hyperspawn/Dropbear-Neck-Assembly)). `source/dropbear_teleop/teleop/neck.py` turns a head pose into the six leg
lengths exactly, from the joint centres in the CAD (the firmware's own `moveHead` mixes the axes linearly, which is only
an approximation). The head works at 20 mm up, where it has room to tilt every way: about 47 deg of turn, 27 down, 15 up
and 16 of roll; poses beyond that are scaled back toward level until every leg fits its 50 mm stroke.

The simulator needed a fix to move the head at all: the CAD locks each leg's twist and lost one of leg 1's top axes, so
the head was over-constrained (20 deg of yaw asked, 0.3 obtained). `newton_sim/usd_fixes.py` makes the top of every leg a
ball joint in memory (the USD on disk is untouched; `DROPBEAR_AUTHORED_NECK=1` keeps the authored joints). Since then the
simulated head lands within 0.4-1.8 deg of the asked pose: `.venv-newton/Scripts/python.exe tools/check_neck.py`.

## Motors against the datasheets

Every session writes `logs/teleop/quest_<date>.motorlog`. When it stops, `tools/teleop_gate.py` prints a verdict per motor and saves
a chart of its operating points on the datasheet torque-speed line. If the window was closed instead, the log is intact:

```bash
.venv-teleop/Scripts/python.exe tools/teleop_gate.py
```

The gate asks two things, at the voltage you give it (`--supply-v`, default 30 V; the motors are rated at 48 V):

- **Possible?** RMS torque against rated, demand above the torque-speed line, speed against no-load, load on the joint stops.
- **Stable?** Fast torque ripple, and joint speed while the target is still.

A pass on a simulated log means the motion fits the datasheets with the CAD's masses. It does not prove the real arm: friction,
backlash, printed-part flex, real masses and how the motor firmware applies its gains are not in it. Results and open points are
in [docs/TELEOP.md](docs/TELEOP.md), section 0.

## Demonstrations without a robot

```bash
.venv-teleop/Scripts/python.exe tools/handheld_capture.py --name cups --task "move the cup to the plate"
```

Same page, no simulator. Hold the controllers and do the task yourself; A or X starts and ends an episode. Each episode is
turned into Dropbear arm motion with the same clutch, IK and joint limits as live teleop, and saved as a LeRobot-style
dataset with a note per episode on how much of it Dropbear's arms can reach. Not tried with a headset yet. Details in
[docs/TELEOP.md](docs/TELEOP.md), section 0.1.

## Test it without a headset

```bash
.venv-teleop/Scripts/python.exe -m pytest tests -q
```

```bash
.venv-teleop/Scripts/python.exe scripts/verify_teleop.py --quest-sim --tag test --no-record --duration 22 --bridge-extra "--motor-profile hw_cem6"
```

The second command runs the simulated robot with simulated Quest packets (`tools/sim_quest_client.py`) and writes its motor log to
`logs/teleop/quest_test.motorlog`. Two tests of the simulator's kernels skip here because they need Warp; run them with
`.venv-newton/Scripts/python.exe -m pytest tests/test_newton_bridge_units.py -q`.

## What is here

| Path | What it is |
|---|---|
| `tools/quest_session.py` | The one command: simulated robot, teleop, `adb reverse`, gate at the end |
| `tools/quest_web/` | The page the headset opens (`app/`), the robot and carapace models, three.js, the Satoshi typeface |
| `tools/build_look.py` | Rebuilds `dropbear.glb` and `carapace.glb` from the CAD and the shell project |
| `source/dropbear_teleop/teleop/quest.py` | The Quest device: grip clutch, mirror, joint limiter, page server |
| `tools/handheld_capture.py`, `source/dropbear_teleop/teleop/handheld.py` | Demonstrations without a robot: capture, retarget to the arms, dataset |
| `tools/teleop_arm.py`, `source/dropbear_teleop/teleop/` | Teleop loop, arm IK, gravity feed-forward, recorder |
| `tools/newton_bridge.py`, `source/dropbear_teleop/newton_sim/` | The simulated robot, speaking the same commands a real robot would |
| `source/dropbear_teleop/sdk/motor_log.py`, `tools/teleop_gate.py` | The motor log and the gate |
| `assets/dropbear.usd`, `data/` | The robot model; calibration, motor data, standing pose |
| `docs/TELEOP.md`, `docs/CONTRACTS.md` | Details and results; the motor and joint contract |

This started as a copy of parts of [dropbear-wbc](https://github.com/Hyperspawn/dropbear-wbc) at commit `7315226` and does not depend
on it. The older Vuer client (`--device webxr`) is still in the code; the Quest path above does not use it.

## How it fits

Part of **Learning and control** (Training, policies, teleop and the control stack). Hub: [dropbear-wbc](https://github.com/Hyperspawn/dropbear-wbc). Neighbours: [dropbear-wbc](https://github.com/Hyperspawn/dropbear-wbc), [dropbear_motions](https://github.com/Hyperspawn/dropbear_motions), [dropbear-locomotion](https://github.com/Hyperspawn/dropbear-locomotion), [dropbear-research](https://github.com/Hyperspawn/dropbear-research), [dropbear_control](https://github.com/Hyperspawn/dropbear_control), [dropbear_sim2real](https://github.com/Hyperspawn/dropbear_sim2real), [dropbear_testing](https://github.com/Hyperspawn/dropbear_testing), [llm-control](https://github.com/Hyperspawn/llm-control).
The whole ecosystem: [Dropbear](https://github.com/Hyperspawn/Dropbear) (start there) · docs: [dropbear_docs](https://github.com/Hyperspawn/dropbear_docs).

## Licence

Code: [PolyForm Noncommercial 1.0.0](LICENSE). Everything else (CAD, models, docs, images, video, data, weights): [CC BY-NC-SA 4.0](LICENSE-ASSETS). Noncommercial use, sharing and remixing are welcome; commercial use needs a license from [Hyperspawn](https://hyperspawn.co) (priyanshu@hyperspawn.co). "Dropbear" and "Hyperspawn" are trademarks: see [TRADEMARKS.md](TRADEMARKS.md). Third-party parts keep their own licences ([THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)).
