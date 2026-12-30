"""Live UDP MAVLink v1/v2 & JSON telemetry bridge plus HIL spacecraft/UAV simulator."""

from __future__ import annotations

import json
import math
import socket
import struct
import threading
import time
from dataclasses import dataclass, replace
from typing import Any, Dict, Optional, Tuple


@dataclass
class TelemetryState:
    """Thread-safe snapshot of live aerospace/UAV digital twin telemetry."""

    source: str = "MANUAL"  # "MANUAL" | "HIL_SIM" | "UDP_LINK"
    callsign: str = "CUBESAT-01"
    pitch_deg: float = 18.0
    yaw_deg: float = -28.0
    roll_deg: float = 0.0
    altitude_m: float = 408.0
    speed_mps: float = 7.66
    battery_pct: float = 96.0
    rssi_dbm: int = -54
    flight_mode: str = "STABILIZED"
    packets_rx: int = 0
    last_packet_ts: float = 0.0
    last_uplink_cmd: str = ""


def parse_telemetry_packet(data: bytes) -> Optional[Dict[str, Any]]:
    """Parse JSON telemetry or MAVLink v1/v2 ATTITUDE/SYS_STATUS/GLOBAL_POSITION_INT packets."""
    if not data:
        return None

    stripped = data.lstrip()
    if stripped.startswith(b"{"):
        try:
            raw = json.loads(stripped.decode("utf-8"))
        except Exception:
            return None
        out: Dict[str, Any] = {}
        for k_src, k_dst in (
            ("pitch_deg", "pitch_deg"), ("pitch", "pitch_deg"),
            ("yaw_deg", "yaw_deg"), ("yaw", "yaw_deg"),
            ("roll_deg", "roll_deg"), ("roll", "roll_deg"),
            ("altitude_m", "altitude_m"), ("alt_m", "altitude_m"), ("alt", "altitude_m"),
            ("speed_mps", "speed_mps"), ("speed", "speed_mps"),
            ("battery_pct", "battery_pct"), ("battery", "battery_pct"),
            ("rssi_dbm", "rssi_dbm"), ("rssi", "rssi_dbm"),
            ("callsign", "callsign"), ("mode", "flight_mode"), ("flight_mode", "flight_mode"),
        ):
            if k_src in raw and raw[k_src] is not None:
                val = raw[k_src]
                if k_dst in ("callsign", "flight_mode"):
                    out[k_dst] = str(val)
                elif k_dst == "rssi_dbm":
                    out[k_dst] = int(val)
                else:
                    out[k_dst] = float(val)
        return out or None

    magic = data[0]
    if magic == 0xFE and len(data) >= 8:
        plen = data[1]
        msgid = data[5]
        payload_start = 6
    elif magic == 0xFD and len(data) >= 12:
        plen = data[1]
        msgid = data[7] | (data[8] << 8) | (data[9] << 16)
        payload_start = 10
    else:
        return None

    payload = data[payload_start: payload_start + plen]
    if len(payload) < plen:
        return None

    if msgid == 30 and len(payload) >= 28:  # MAVLINK_MSG_ID_ATTITUDE
        _boot_ms, roll_r, pitch_r, yaw_r, _rs, _ps, _ys = struct.unpack("<Iffffff", payload[:28])
        return {
            "roll_deg": math.degrees(roll_r),
            "pitch_deg": math.degrees(pitch_r),
            "yaw_deg": math.degrees(yaw_r) % 360.0,
        }
    if msgid == 1 and len(payload) >= 31:  # MAVLINK_MSG_ID_SYS_STATUS
        bat_rem = struct.unpack("<b", payload[30:31])[0]
        if 0 <= bat_rem <= 100:
            return {"battery_pct": float(bat_rem)}
    if msgid == 33 and len(payload) >= 20:  # MAVLINK_MSG_ID_GLOBAL_POSITION_INT
        _boot, _lat, _lon, _alt_mm, rel_alt_mm = struct.unpack("<Iiiii", payload[:20])
        return {"altitude_m": float(rel_alt_mm) / 1000.0}
    return None


class TelemetryBridge:
    """Thread-safe UDP MAVLink/JSON telemetry receiver & built-in HIL simulator."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = TelemetryState()
        self._stop_event = threading.Event()
        self._udp_sock: Optional[socket.socket] = None
        self._udp_thread: Optional[threading.Thread] = None
        self._sim_thread: Optional[threading.Thread] = None
        self._sim_active = False
        self._last_peer: Optional[Tuple[str, int]] = None

    def get_state(self) -> TelemetryState:
        with self._lock:
            return replace(self._state)

    def inject_packet(self, data: bytes, peer: Optional[Tuple[str, int]] = None) -> bool:
        """Parse and apply one raw MAVLink/JSON packet cleanly (also unit-testable)."""
        parsed = parse_telemetry_packet(data)
        if not parsed:
            return False
        with self._lock:
            self._state.source = "UDP_LINK"
            self._state.packets_rx += 1
            self._state.last_packet_ts = time.monotonic()
            if peer is not None:
                self._last_peer = peer
            for k, v in parsed.items():
                setattr(self._state, k, v)
        return True

    def start_udp(self, port: int = 14550, host: str = "127.0.0.1") -> bool:
        if self._udp_thread is not None and self._udp_thread.is_alive():
            return True
        try:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((host, int(port)))
            sock.settimeout(0.2)
        except Exception:
            return False

        self._udp_sock = sock
        self._stop_event.clear()
        self._udp_thread = threading.Thread(target=self._udp_loop, daemon=True)
        self._udp_thread.start()
        return True

    def _udp_loop(self) -> None:
        sock = self._udp_sock
        if sock is None:
            return
        while not self._stop_event.is_set():
            try:
                data, addr = sock.recvfrom(4096)
                self.inject_packet(data, peer=addr)
            except socket.timeout:
                continue
            except OSError:
                break

    def start_hil_sim(self) -> None:
        if self._sim_active:
            return
        self._sim_active = True
        with self._lock:
            self._state.source = "HIL_SIM"
        self._sim_thread = threading.Thread(target=self._sim_loop, daemon=True)
        self._sim_thread.start()

    def stop_hil_sim(self) -> None:
        self._sim_active = False
        with self._lock:
            if self._state.source == "HIL_SIM":
                self._state.source = "MANUAL"

    @property
    def is_sim_active(self) -> bool:
        return self._sim_active

    @property
    def is_udp_active(self) -> bool:
        return self._udp_thread is not None and self._udp_thread.is_alive()

    def _sim_loop(self) -> None:
        t0 = time.monotonic()
        while self._sim_active and not self._stop_event.is_set():
            dt = time.monotonic() - t0
            with self._lock:
                if self._state.flight_mode == "WAYPOINT_HOLD":
                    pitch = 2.5 * math.sin(dt * 0.4)
                    roll = 1.5 * math.cos(dt * 0.4)
                    yaw = (self._state.yaw_deg + 0.3) % 360.0
                    alt = self._state.altitude_m
                elif self._state.flight_mode == "RTL":
                    pitch = -6.0
                    roll = 4.0 * math.sin(dt * 0.8)
                    yaw = (self._state.yaw_deg + 1.8) % 360.0
                    alt = max(12.0, self._state.altitude_m - 0.35)
                else:
                    pitch = 16.0 * math.sin(dt * 0.7)
                    roll = 12.0 * math.cos(dt * 0.5)
                    yaw = (dt * 24.0) % 360.0
                    alt = 408.0 + 3.2 * math.sin(dt * 0.35)

                self._state.pitch_deg = pitch
                self._state.roll_deg = roll
                self._state.yaw_deg = yaw
                self._state.altitude_m = alt
                self._state.battery_pct = max(20.0, self._state.battery_pct - 0.002)
                self._state.rssi_dbm = -52 - int(3 * abs(math.sin(dt * 0.9)))
            time.sleep(0.05)

    def send_command(
        self,
        cmd_name: str,
        uplink_host: Optional[str] = None,
        uplink_port: Optional[int] = None,
    ) -> str:
        """Apply a tactical mode command and optionally transmit JSON uplink over UDP."""
        cmd = cmd_name.strip().upper()
        with self._lock:
            self._state.last_uplink_cmd = cmd
            if cmd in ("HOLD", "WAYPOINT_HOLD"):
                self._state.flight_mode = "WAYPOINT_HOLD"
            elif cmd in ("RTL", "RETURN_TO_LAUNCH"):
                self._state.flight_mode = "RTL"
            elif cmd in ("EMERGENCY_STOP", "ABORT"):
                self._state.flight_mode = "EMERGENCY_STOP"
            elif cmd in ("STABILIZED", "RESUME"):
                self._state.flight_mode = "STABILIZED"
            peer = self._last_peer

        target = (uplink_host, uplink_port) if (uplink_host and uplink_port) else peer
        if target is not None:
            sock = self._udp_sock
            close_tmp = False
            try:
                if sock is None:
                    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
                    close_tmp = True
                pkt = json.dumps({"type": "JARVIS_UPLINK", "cmd": cmd, "ts": round(time.time(), 3)}).encode("utf-8")
                sock.sendto(pkt, target)
            except Exception:
                pass
            finally:
                if close_tmp and sock is not None:
                    sock.close()
        return f"Mission Uplink -> {cmd}"

    def stop(self) -> None:
        self._sim_active = False
        self._stop_event.set()
        if self._udp_sock is not None:
            try:
                self._udp_sock.close()
            except Exception:
                pass
            self._udp_sock = None
