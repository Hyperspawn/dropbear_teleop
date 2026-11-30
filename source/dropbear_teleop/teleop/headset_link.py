"""The link between the headset and this PC, by USB or Wi-Fi, through adb.

Either way the headset opens ``http://localhost:<port>`` and ``adb reverse`` carries it to this PC. WebXR only runs on https or
localhost, so this needs no certificate, and the page server keeps listening on 127.0.0.1 only: nothing on the network can reach
it, and the PC's firewall is not involved.

Over Wi-Fi the adb connection itself crosses the network. ``adb tcpip`` needs the cable once and makes the headset listen for adb
until it reboots. Only PCs already allowed in the headset can use that, but the traffic is not encrypted. The headset's address is
kept in ``.headset``, so later sessions find it without the cable.

Stdlib only.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import time
from pathlib import Path

ADB_TCP_PORT = 5555
CONNECT_TRIES = 8  # adbd restarts after ``tcpip``: a few seconds until it answers on the network


def find_adb() -> str | None:
    sdk = Path(os.environ.get("LOCALAPPDATA", "")) / "Android" / "Sdk" / "platform-tools" / "adb.exe"
    return shutil.which("adb") or (str(sdk) if sdk.exists() else None)


def parse_devices(text: str) -> list[tuple[str, str]]:
    """``adb devices`` -> [(serial, state)]."""
    out, listed = [], False
    for line in text.splitlines():
        if line.startswith("List of devices"):
            listed = True
        elif listed and len(line.split()) >= 2:
            out.append((line.split()[0], line.split()[1]))
    return out


def is_network(serial: str) -> bool:
    return ":" in serial or "._tcp" in serial


def parse_ip(text: str) -> str | None:
    """The address in ``ip -f inet addr show wlan0``."""
    m = re.search(r"inet (\d+\.\d+\.\d+\.\d+)", text)
    return m.group(1) if m else None


class HeadsetLink:
    """Call :meth:`ensure` at the start and every few seconds: it links the headset, or puts a lost link back.

    Without ``prefer_wifi`` a plugged-in headset uses the cable and an unplugged one is looked for at its saved address. With it, a
    plugged-in headset is switched to Wi-Fi once per session; if that fails the cable keeps working."""

    def __init__(self, adb: str, port: int, state_file: Path, prefer_wifi: bool = False, run=subprocess.run, sleep=time.sleep,
                 log=lambda msg: print(f"[session] {msg}", flush=True)):
        self.adb, self.port, self.state_file, self.prefer_wifi = adb, int(port), Path(state_file), bool(prefer_wifi)
        self.run, self.sleep, self.log = run, sleep, log
        self.target: str | None = None
        self.wifi_failed = False
        self._said: str | None = None

    def _adb(self, *args: str, timeout: float = 15.0) -> tuple[bool, str]:
        try:
            r = self.run([self.adb, *args], capture_output=True, text=True, timeout=timeout)
        except (subprocess.TimeoutExpired, OSError):
            return False, ""
        return r.returncode == 0, (r.stdout or "") + (r.stderr or "")

    def _say(self, key: str, message: str) -> None:
        """Log a state once, not every few seconds."""
        if key != self._said:
            self._said = key
            self.log(message)

    def devices(self) -> list[tuple[str, str]]:
        ok, text = self._adb("devices")
        return parse_devices(text) if ok else []

    def _state(self, serial: str) -> str | None:
        return dict(self.devices()).get(serial)

    def _connect(self, serial: str) -> str | None:
        if self._state(serial) == "offline":  # adb says "already connected" to a dead connection until it is dropped
            self._adb("disconnect", serial, timeout=8.0)
        self._adb("connect", serial, timeout=8.0)
        return self._state(serial)

    def _switch_to_wifi(self, usb: str) -> str | None:
        ok, text = self._adb("-s", usb, "shell", "ip", "-f", "inet", "addr", "show", "wlan0")
        ip = parse_ip(text) if ok else None
        if ip is None:
            self.wifi_failed = True
            self.log("the headset is not on Wi-Fi: join the same network as this PC. Using the cable for now.")
            return None
        serial = f"{ip}:{ADB_TCP_PORT}"
        state = None
        if self._adb("-s", usb, "tcpip", str(ADB_TCP_PORT))[0]:
            for _ in range(CONNECT_TRIES):
                self.sleep(1.0)
                state = self._connect(serial)
                if state == "device":
                    self.state_file.write_text(ip + "\n", encoding="utf-8")
                    return serial
        self.wifi_failed = True
        if state == "unauthorized":
            self.log("allow this PC in the headset for Wi-Fi debugging. Using the cable for now.")
        else:
            self.log(f"this PC cannot reach the headset at {ip}. Check that both are on the same Wi-Fi network. Some shared networks "
                     "block devices from seeing each other; a phone hotspot both join gets around that. Using the cable for now.")
        return None

    def _connect_saved(self) -> str | None:
        try:
            ip = self.state_file.read_text(encoding="utf-8").strip()
        except OSError:
            return None
        if not ip:
            return None
        serial = f"{ip}:{ADB_TCP_PORT}"
        if self._connect(serial) == "device":
            return serial
        self._say("saved", f"no headset on the cable, and none at {ip}. If it rebooted or changed network, plug in the cable and run "
                           "this with --wifi. Running anyway; it links as soon as it appears.")
        return None

    def ensure(self) -> bool:
        """True when the headset can reach this PC."""
        devices = self.devices()
        ready = [s for s, st in devices if st == "device"]
        usb, net = [s for s in ready if not is_network(s)], [s for s in ready if is_network(s)]
        if self.prefer_wifi and usb and not net and not self.wifi_failed:
            switched = self._switch_to_wifi(usb[0])
            if switched:
                net = [switched]
            else:
                usb = [s for s, st in self.devices() if st == "device" and not is_network(s)]
        order = net + usb if self.prefer_wifi else usb + net
        if not order:
            saved = self._connect_saved()
            order = [saved] if saved else []
        if not order:
            was_linked, self.target = self.target is not None, None
            if was_linked:
                self._said = None
                self._say("lost", "the headset link dropped: the arms hold. Trying to get it back.")
            elif any(st == "unauthorized" for _, st in devices):
                self._say("unauthorized", "allow USB debugging in the headset.")
            elif not self.state_file.exists():
                self._say("none", "no headset on adb (connect the USB-C cable and turn developer mode on). Running anyway; it links as "
                                  "soon as it appears.")
            return False
        serial = order[0]
        forward = f"tcp:{self.port}"
        listed, text = self._adb("-s", serial, "reverse", "--list")
        if not (listed and f"{forward} {forward}" in text) and not self._adb("-s", serial, "reverse", forward, forward)[0]:
            self.target = None
            return False
        if serial != self.target:
            self.target = serial
            how = f"Wi-Fi ({serial.split(':')[0]}); you can unplug the cable" if is_network(serial) else "USB"
            self._say(f"linked {serial}", f"headset linked over {how}. In its browser open http://localhost:{self.port} and press "
                                          "Enter passthrough.")
        return True
