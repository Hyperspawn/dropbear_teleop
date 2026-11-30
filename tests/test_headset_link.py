"""The headset link (``dropbear_teleop.teleop.headset_link``) against a fake adb: no headset needed."""
from __future__ import annotations

import subprocess
from types import SimpleNamespace

import sdk_test_paths  # noqa: F401  (adds source/)

from dropbear_teleop.teleop.headset_link import HeadsetLink, is_network, parse_devices, parse_ip  # noqa: E402

USB, IP = "2G0YC1ZF8R0ABC", "192.168.1.23"
NET = f"{IP}:5555"


class FakeAdb:
    """Just enough of adb: a headset on the cable and/or on the network, ``reverse`` kept per device."""

    def __init__(self, usb=True, on_wifi=True, reachable=True, tcpip_on=False, usb_state="device", net_state="device", hang=()):
        self.usb, self.on_wifi, self.reachable, self.tcpip_on = usb, on_wifi, reachable, tcpip_on
        self.usb_state, self.net_state, self.hang = usb_state, net_state, hang
        self.connected = False
        self.reversed: set[str] = set()
        self.calls: list[list[str]] = []

    def __call__(self, cmd, capture_output, text, timeout):
        args = cmd[1:]
        self.calls.append(args)
        if args[0] in self.hang:
            raise subprocess.TimeoutExpired(cmd, timeout)
        out, rc = "", 0
        serial = None
        if args[0] == "-s":
            serial, args = args[1], args[2:]
        if args[0] == "devices":
            rows = ([f"{USB}\t{self.usb_state}"] if self.usb else []) + ([f"{NET}\t{self.net_state}"] if self.connected else [])
            out = "\n".join(["List of devices attached", *rows, ""])
        elif args[0] == "shell":
            out = f"    inet {IP}/24 brd 192.168.1.255 scope global wlan0\n" if self.on_wifi else ""
        elif args[0] == "tcpip":
            self.tcpip_on = True
        elif args[0] == "disconnect":
            self.connected = False
        elif args[0] == "connect":
            if self.connected:  # like adb: "already connected", whatever state that connection is in
                return SimpleNamespace(returncode=0, stdout=f"already connected to {NET}", stderr="")
            self.net_state = "device" if self.net_state == "offline" else self.net_state
            self.connected = self.tcpip_on and self.reachable
            out = f"connected to {NET}" if self.connected else f"failed to connect to {NET}"
        elif args[0] == "reverse" and args[1] == "--list":
            out = f"{serial} tcp:8012 tcp:8012\n" if serial in self.reversed else ""
        elif args[0] == "reverse":
            self.reversed.add(serial)
        return SimpleNamespace(returncode=rc, stdout=out, stderr="")

    def did(self, *needle) -> bool:
        return any(all(n in c for n in needle) for c in self.calls)


def make(fake, tmp_path, prefer_wifi=False):
    msgs: list[str] = []
    return HeadsetLink("adb", 8012, tmp_path / ".headset", prefer_wifi=prefer_wifi, run=fake, sleep=lambda _: None, log=msgs.append), msgs


def test_parsers():
    assert parse_devices(f"* daemon started\nList of devices attached\n{USB}\tdevice\n{NET}\tunauthorized\n\n") == [(USB, "device"), (NET, "unauthorized")]
    assert parse_ip("3: wlan0\n    inet 10.0.0.7/24 brd 10.0.0.255 scope global wlan0\n") == "10.0.0.7" and parse_ip("") is None
    assert is_network(NET) and is_network("adb-1._adb-tls-connect._tcp") and not is_network(USB)


def test_cable_by_default(tmp_path):
    fake = FakeAdb()
    link, msgs = make(fake, tmp_path)
    assert link.ensure() and link.target == USB and USB in fake.reversed
    assert not fake.did("tcpip") and "USB" in msgs[-1] and "localhost:8012" in msgs[-1]


def test_wifi_switches_once_saves_the_address_and_reverses_over_the_network(tmp_path):
    fake = FakeAdb()
    link, msgs = make(fake, tmp_path, prefer_wifi=True)
    assert link.ensure() and link.target == NET and NET in fake.reversed and USB not in fake.reversed
    assert (tmp_path / ".headset").read_text().strip() == IP and "Wi-Fi" in msgs[-1] and "unplug" in msgs[-1]
    fake.calls.clear()
    fake.usb = False  # the cable comes out
    assert link.ensure() and link.target == NET and not fake.did("tcpip")


def test_later_session_finds_the_headset_without_the_cable_or_the_flag(tmp_path):
    (tmp_path / ".headset").write_text(IP + "\n")
    fake = FakeAdb(usb=False, tcpip_on=True)
    link, msgs = make(fake, tmp_path)
    assert link.ensure() and link.target == NET and "Wi-Fi" in msgs[-1]


def test_after_a_headset_reboot_it_says_to_plug_in(tmp_path):
    (tmp_path / ".headset").write_text(IP + "\n")
    fake = FakeAdb(usb=False, tcpip_on=False)  # a reboot turns tcpip off
    link, msgs = make(fake, tmp_path)
    assert not link.ensure() and "--wifi" in msgs[-1]
    assert not link.ensure() and len(msgs) == 1, "said once, not every few seconds"


def test_unreachable_headset_falls_back_to_the_cable_and_does_not_retry(tmp_path):
    fake = FakeAdb(reachable=False)
    link, msgs = make(fake, tmp_path, prefer_wifi=True)
    assert link.ensure() and link.target == USB
    assert any("same Wi-Fi" in m for m in msgs) and not (tmp_path / ".headset").exists()
    fake.calls.clear()
    assert link.ensure() and not fake.did("tcpip")


def test_headset_not_on_wifi_falls_back_to_the_cable(tmp_path):
    fake = FakeAdb(on_wifi=False)
    link, msgs = make(fake, tmp_path, prefer_wifi=True)
    assert link.ensure() and link.target == USB and not fake.did("tcpip") and "not on Wi-Fi" in msgs[0]


def test_wifi_permission_prompt_is_reported(tmp_path):
    fake = FakeAdb(net_state="unauthorized")
    link, msgs = make(fake, tmp_path, prefer_wifi=True)
    assert link.ensure() and link.target == USB and any("allow this PC" in m for m in msgs)


def test_nothing_connected_and_usb_permission(tmp_path):
    link, msgs = make(FakeAdb(usb=False), tmp_path)
    assert not link.ensure() and "no headset" in msgs[-1]
    link, msgs = make(FakeAdb(usb_state="unauthorized"), tmp_path)
    assert not link.ensure() and "allow USB debugging" in msgs[-1]


def test_lost_link_comes_back_by_itself(tmp_path):
    fake = FakeAdb()
    link, msgs = make(fake, tmp_path, prefer_wifi=True)
    assert link.ensure()
    fake.usb, fake.connected = False, False  # headset asleep or out of range
    fake.tcpip_on, fake.reachable = True, False
    assert not link.ensure() and link.target is None and any("dropped" in m for m in msgs)
    fake.reachable = True
    fake.reversed.clear()  # the reverse does not survive the drop
    assert link.ensure() and link.target == NET and NET in fake.reversed


def test_an_offline_connection_is_dropped_and_made_again(tmp_path):
    (tmp_path / ".headset").write_text(IP + "\n")
    fake = FakeAdb(usb=False, tcpip_on=True, net_state="offline")
    fake.connected = True
    link, _ = make(fake, tmp_path)
    assert link.ensure() and link.target == NET and fake.did("disconnect")


def test_lost_reverse_is_put_back(tmp_path):
    fake = FakeAdb()
    link, msgs = make(fake, tmp_path)
    assert link.ensure()
    fake.reversed.clear()
    n = len(msgs)
    assert link.ensure() and USB in fake.reversed and len(msgs) == n


def test_a_hung_adb_does_not_stop_the_session(tmp_path):
    link, _ = make(FakeAdb(hang=("devices",)), tmp_path)
    assert not link.ensure()
