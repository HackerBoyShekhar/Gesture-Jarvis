"""3D Spacecraft Digital Twin & Mission Control Telemetry Inspector controlled by hand gestures."""

from __future__ import annotations

import math
import time
import tkinter as tk
from typing import Callable, List, Optional, Tuple

import numpy as np

from telemetry_bridge import TelemetryBridge


def _build_spacecraft_geometry() -> Tuple[np.ndarray, List[Tuple[int, int, str]]]:
    """Return 3D vertices and colored edges (idx_a, idx_b, color) for a CubeSat + solar wings."""
    verts: List[List[float]] = []
    edges: List[Tuple[int, int, str]] = []

    # 0..7: Main spacecraft bus (rectangular prism)
    bw, bh, bd = 0.65, 0.55, 0.90
    for sx in (-1, 1):
        for sy in (-1, 1):
            for sz in (-1, 1):
                verts.append([sx * bw, sy * bh, sz * bd])
    box_edges = [
        (0, 1), (2, 3), (4, 5), (6, 7),
        (0, 2), (1, 3), (4, 6), (5, 7),
        (0, 4), (1, 5), (2, 6), (3, 7),
    ]
    for a, b in box_edges:
        edges.append((a, b, "#00e5ff"))

    # 8..11: Left solar array wing, 12..15: Right solar array wing
    for base_idx, sign in ((8, -1.0), (12, 1.0)):
        x_in = sign * 0.75
        x_out = sign * 2.45
        y_w = 0.42
        verts.extend([
            [x_in, -y_w, -0.15],
            [x_out, -y_w, -0.15],
            [x_out, y_w, 0.15],
            [x_in, y_w, 0.15],
        ])
        for a, b in ((0, 1), (1, 2), (2, 3), (3, 0)):
            edges.append((base_idx + a, base_idx + b, "#ffd54f"))
        # Solar panel cross-rib
        edges.append((base_idx + 0, base_idx + 2, "#b28900"))

    # 16..20: High-gain dish antenna at +Z nose
    dish_base = len(verts)
    verts.append([0.0, 0.0, bd])
    verts.append([0.0, 0.0, bd + 0.55])
    dish_ring = []
    for k in range(6):
        ang = k * (math.pi / 3.0)
        dish_ring.append(len(verts))
        verts.append([0.48 * math.cos(ang), 0.48 * math.sin(ang), bd + 0.42])
    edges.append((dish_base, dish_base + 1, "#00ffaa"))
    for k in range(6):
        edges.append((dish_ring[k], dish_ring[(k + 1) % 6], "#00ffaa"))
        edges.append((dish_base, dish_ring[k], "#009e73"))

    return np.asarray(verts, dtype=np.float32), edges


class SpacecraftRenderer:
    """Pure-NumPy 3D rotation & perspective projection engine for unit-testable telemetry."""

    def __init__(self) -> None:
        self.vertices, self.edges = _build_spacecraft_geometry()
        self.pitch_deg: float = 18.0
        self.yaw_deg: float = -28.0
        self.roll_deg: float = 0.0
        self.zoom: float = 1.0

    def set_attitude(self, pitch_deg: float, yaw_deg: float, roll_deg: float = 0.0) -> None:
        self.pitch_deg = max(-85.0, min(85.0, pitch_deg))
        self.yaw_deg = yaw_deg % 360.0
        self.roll_deg = roll_deg % 360.0

    def set_zoom(self, zoom: float) -> None:
        self.zoom = max(0.45, min(2.4, zoom))

    def adjust_zoom(self, delta: float) -> None:
        self.set_zoom(self.zoom + delta)

    def reset(self) -> None:
        self.pitch_deg = 18.0
        self.yaw_deg = -28.0
        self.roll_deg = 0.0
        self.zoom = 1.0

    def project(self, width: int, height: int) -> List[Tuple[int, int, int, int, str]]:
        """Project 3D spacecraft edges to 2D canvas segments [(x1, y1, x2, y2, color)]."""
        rx = math.radians(self.pitch_deg)
        ry = math.radians(self.yaw_deg)
        rz = math.radians(self.roll_deg)

        mx = np.array([
            [1, 0, 0],
            [0, math.cos(rx), -math.sin(rx)],
            [0, math.sin(rx), math.cos(rx)],
        ], dtype=np.float32)
        my = np.array([
            [math.cos(ry), 0, math.sin(ry)],
            [0, 1, 0],
            [-math.sin(ry), 0, math.cos(ry)],
        ], dtype=np.float32)
        mz = np.array([
            [math.cos(rz), -math.sin(rz), 0],
            [math.sin(rz), math.cos(rz), 0],
            [0, 0, 1],
        ], dtype=np.float32)

        rot = mz @ mx @ my
        transformed = self.vertices @ rot.T

        cam_dist = 4.6 / max(self.zoom, 0.25)
        scale = min(width, height) * 0.42
        cx, cy = width / 2.0, height / 2.0

        pts_2d: List[Tuple[int, int]] = []
        for vx, vy, vz in transformed:
            denom = max(cam_dist - float(vz), 0.6)
            factor = scale / denom
            px = int(round(cx + float(vx) * factor))
            py = int(round(cy - float(vy) * factor))
            pts_2d.append((px, py))

        segments: List[Tuple[int, int, int, int, str]] = []
        for a, b, col in self.edges:
            x1, y1 = pts_2d[a]
            x2, y2 = pts_2d[b]
            segments.append((x1, y1, x2, y2, col))
        return segments


class MissionControlWindow:
    """Interactive 3D Spacecraft Digital Twin & Live MAVLink/UDP Telemetry Inspector."""

    def __init__(
        self,
        parent: tk.Misc,
        telemetry: Optional[TelemetryBridge] = None,
        udp_port: int = 14550,
        on_command: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.parent = parent
        self.renderer = SpacecraftRenderer()
        self.telemetry = telemetry or TelemetryBridge()
        self.udp_port = udp_port
        self.on_command = on_command
        self._win: Optional[tk.Toplevel] = None
        self._canvas: Optional[tk.Canvas] = None
        self._lbl_tel: Optional[tk.Label] = None
        self._btn_sim: Optional[tk.Button] = None
        self._btn_udp: Optional[tk.Button] = None
        self._auto_spin = True
        self._last_manual_steer_ts: float = 0.0

    @property
    def is_visible(self) -> bool:
        return self._win is not None and bool(self._win.winfo_exists())

    def show(self) -> None:
        if self.is_visible:
            assert self._win is not None
            self._win.lift()
            return

        win = tk.Toplevel(self.parent)
        win.title("JARVIS // 3D Spacecraft Digital Twin & Mission Telemetry")
        win.configure(bg="#040914")
        win.geometry("700x520")
        win.protocol("WM_DELETE_WINDOW", self.hide)

        top = tk.Frame(win, bg="#0a1426", pady=6, padx=12)
        top.pack(fill=tk.X)
        tk.Label(
            top,
            text="MISSION TELEMETRY // 3D ATTITUDE & GCS",
            bg="#0a1426",
            fg="#00e5ff",
            font=("Consolas", 11, "bold"),
        ).pack(side=tk.LEFT)

        tk.Button(
            top,
            text="Reset",
            command=self.reset_attitude,
            bg="#152b47",
            fg="#e6f7ff",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=8,
        ).pack(side=tk.RIGHT, padx=(4, 0))

        tk.Button(
            top,
            text="RTL",
            command=lambda: self._send_uplink("RTL"),
            bg="#5c1e28",
            fg="#ffd6dc",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=8,
        ).pack(side=tk.RIGHT, padx=4)

        tk.Button(
            top,
            text="HOLD",
            command=lambda: self._send_uplink("WAYPOINT_HOLD"),
            bg="#1c3b57",
            fg="#e6f7ff",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=8,
        ).pack(side=tk.RIGHT, padx=4)

        self._btn_udp = tk.Button(
            top,
            text=f"UDP :{self.udp_port}",
            command=self._toggle_udp,
            bg="#152b47",
            fg="#e6f7ff",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=8,
        )
        self._btn_udp.pack(side=tk.RIGHT, padx=4)

        self._btn_sim = tk.Button(
            top,
            text="HIL Sim",
            command=self._toggle_hil_sim,
            bg="#152b47",
            fg="#e6f7ff",
            relief=tk.FLAT,
            font=("Segoe UI", 8, "bold"),
            padx=8,
        )
        self._btn_sim.pack(side=tk.RIGHT, padx=4)

        canvas = tk.Canvas(win, bg="#03070f", highlightthickness=1, highlightbackground="#123254")
        canvas.pack(fill=tk.BOTH, expand=True, padx=10, pady=8)

        lbl_tel = tk.Label(
            win,
            text="PITCH: 18.0° | YAW: -28.0° | ZOOM: 1.00x | Move hand in MISSION mode to steer",
            bg="#040914",
            fg="#8be9fd",
            font=("Consolas", 9),
            pady=6,
        )
        lbl_tel.pack(fill=tk.X)

        self._win = win
        self._canvas = canvas
        self._lbl_tel = lbl_tel
        self._refresh_link_buttons()
        self._tick()

    def _refresh_link_buttons(self) -> None:
        if self._btn_sim is not None:
            on = self.telemetry.is_sim_active
            self._btn_sim.configure(bg="#00b8d4" if on else "#152b47", fg="#04101c" if on else "#e6f7ff")
        if self._btn_udp is not None:
            on = self.telemetry.is_udp_active
            self._btn_udp.configure(bg="#00e676" if on else "#152b47", fg="#04101c" if on else "#e6f7ff")

    def _toggle_hil_sim(self) -> None:
        if self.telemetry.is_sim_active:
            self.telemetry.stop_hil_sim()
        else:
            self.telemetry.start_hil_sim()
            self._auto_spin = False
        self._refresh_link_buttons()

    def _toggle_udp(self) -> None:
        if not self.telemetry.is_udp_active:
            ok = self.telemetry.start_udp(port=self.udp_port)
            if self.on_command is not None:
                self.on_command(
                    f"Telemetry UDP MAVLink/JSON listening on 127.0.0.1:{self.udp_port}"
                    if ok
                    else f"UDP port {self.udp_port} busy or unavailable"
                )
        self._refresh_link_buttons()

    def _send_uplink(self, cmd: str) -> None:
        msg = self.telemetry.send_command(cmd)
        if self.on_command is not None:
            self.on_command(msg)

    def hide(self) -> None:
        if self._win is not None:
            try:
                self._win.destroy()
            except Exception:
                pass
            self._win = None
            self._canvas = None
            self._lbl_tel = None
            self._btn_sim = None
            self._btn_udp = None

    def reset_attitude(self) -> None:
        self.renderer.reset()
        self.telemetry.send_command("STABILIZED")
        self._last_manual_steer_ts = 0.0
        self._auto_spin = not self.telemetry.is_sim_active

    def steer_from_hand(self, nx: float, ny: float) -> None:
        self._auto_spin = False
        self._last_manual_steer_ts = time.monotonic()
        yaw = (nx - 0.5) * 320.0
        pitch = (0.5 - ny) * 140.0
        self.renderer.set_attitude(pitch_deg=pitch, yaw_deg=yaw)

    def zoom_delta(self, delta: float) -> None:
        self.renderer.adjust_zoom(delta)

    def _tick(self) -> None:
        if not self.is_visible or self._canvas is None or self._lbl_tel is None:
            return
        tel = self.telemetry.get_state()
        now = time.monotonic()
        live_link = tel.source in ("HIL_SIM", "UDP_LINK")
        if live_link and (now - self._last_manual_steer_ts) > 1.2:
            self.renderer.set_attitude(tel.pitch_deg, tel.yaw_deg, tel.roll_deg)
        elif self._auto_spin and not live_link:
            self.renderer.yaw_deg = (self.renderer.yaw_deg + 1.1) % 360.0

        c = self._canvas
        w = max(c.winfo_width(), 640)
        h = max(c.winfo_height(), 380)
        c.delete("all")

        # Orbital radar grid rings
        cx, cy = w // 2, h // 2
        for rad in (70, 140, 210):
            c.create_oval(cx - rad, cy - rad, cx + rad, cy + rad, outline="#0c2038", width=1)
        c.create_line(0, cy, w, cy, fill="#0a1c30")
        c.create_line(cx, 0, cx, h, fill="#0a1c30")

        for x1, y1, x2, y2, col in self.renderer.project(w, h):
            c.create_line(x1, y1, x2, y2, fill=col, width=2)

        # Live aerospace telemetry corner HUD blocks
        left_hud = (
            f"CALLSIGN: {tel.callsign}\n"
            f"LINK SRC: {tel.source} (RX:{tel.packets_rx})\n"
            f"FLIGHT  : {tel.flight_mode}"
        )
        right_hud = (
            f"ALT : {tel.altitude_m:6.1f} m\n"
            f"SPD : {tel.speed_mps:6.2f} m/s\n"
            f"BAT : {tel.battery_pct:5.1f}% | RSSI {tel.rssi_dbm}dBm"
        )
        c.create_text(14, 14, anchor="nw", text=left_hud, fill="#00e5ff", font=("Consolas", 9))
        c.create_text(w - 14, 14, anchor="ne", text=right_hud, fill="#80ffaa", font=("Consolas", 9))

        self._lbl_tel.configure(
            text=(
                f"PITCH: {self.renderer.pitch_deg:+5.1f}°  |  "
                f"YAW: {self.renderer.yaw_deg:5.1f}°  |  "
                f"ROLL: {self.renderer.roll_deg:+5.1f}°  |  "
                f"ZOOM: {self.renderer.zoom:4.2f}x  |  "
                f"2-Finger=HOLD  Thumb+Pinky=RTL  Palm=Reset"
            )
        )
        self._win.after(33, self._tick)  # type: ignore[union-attr]
