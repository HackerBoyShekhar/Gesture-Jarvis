"""Sci-fi JARVIS OpenCV HUD animations: Arc reticles, neon trails, ripples, gauges, and toasts."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

from hand_tracking import INDEX_TIP, HandData


@dataclass
class _Ripple:
    x: int
    y: int
    start_t: float
    color: Tuple[int, int, int]
    max_radius: int = 58
    duration: float = 0.48


@dataclass
class _Toast:
    text: str
    color: Tuple[int, int, int]
    start_t: float
    duration: float = 1.9


class HudEffectsEngine:
    """Maintains temporal animation state and renders JARVIS HUD effects onto BGR frames."""

    def __init__(self) -> None:
        self._trail: Deque[Tuple[int, int, float]] = deque(maxlen=14)
        self._ripples: List[_Ripple] = []
        self._toast: Optional[_Toast] = None
        self._flash_until: float = 0.0
        self._prev_gesture: str = ""
        self._last_action_text: str = ""
        self._level_percent: Optional[int] = None

    def trigger_ripple(
        self,
        x: int,
        y: int,
        color: Tuple[int, int, int] = (0, 235, 255),
        max_radius: int = 58,
        now: Optional[float] = None,
    ) -> None:
        ts = time.monotonic() if now is None else now
        self._ripples.append(_Ripple(x=x, y=y, start_t=ts, color=color, max_radius=max_radius))

    def trigger_toast(
        self,
        text: str,
        color: Tuple[int, int, int] = (0, 240, 255),
        now: Optional[float] = None,
    ) -> None:
        ts = time.monotonic() if now is None else now
        self._toast = _Toast(text=text[:42], color=color, start_t=ts)

    def trigger_shutter_flash(self, now: Optional[float] = None) -> None:
        ts = time.monotonic() if now is None else now
        self._flash_until = ts + 0.24

    def notify_result(
        self,
        gesture_name: str,
        action_triggered: Optional[str],
        hands: List[HandData],
        frame_shape: Tuple[int, int],
        now: Optional[float] = None,
    ) -> None:
        """Update trails, ripples, gauges, flashes, and toasts from the latest GestureResult."""
        ts = time.monotonic() if now is None else now
        h, w = frame_shape

        if hands:
            primary = hands[0]
            ix, iy = primary.pixel_landmarks[INDEX_TIP]
            if gesture_name in ("CURSOR", "DRAGGING", "KEYBOARD_CURSOR"):
                self._trail.append((ix, iy, ts))

            if gesture_name in ("LEFT_CLICK", "DOUBLE_CLICK", "RIGHT_CLICK", "DRAGGING", "DROP"):
                if gesture_name != self._prev_gesture:
                    color = (0, 255, 140) if gesture_name in ("DRAGGING", "DROP") else (0, 235, 255)
                    self.trigger_ripple(ix, iy, color=color, max_radius=62, now=ts)
        else:
            self._trail.clear()

        if action_triggered and action_triggered != self._last_action_text:
            self._last_action_text = action_triggered
            low = action_triggered.lower()
            if "volume:" in low:
                try:
                    self._level_percent = int("".join(c for c in action_triggered.split(":")[1] if c.isdigit()))
                except Exception:
                    pass
            elif "brightness:" in low:
                try:
                    self._level_percent = int("".join(c for c in action_triggered.split(":")[1] if c.isdigit()))
                except Exception:
                    pass
            else:
                toast_color = (0, 255, 170) if ("merge" in low or "screenshot" in low) else (0, 235, 255)
                self.trigger_toast(action_triggered, color=toast_color, now=ts)

            if gesture_name == "SCREENSHOT":
                self.trigger_shutter_flash(now=ts)

            if gesture_name == "MERGE_FOLDERS" and len(hands) >= 2:
                mx = int((hands[0].palm_center[0] + hands[1].palm_center[0]) * 0.5 * w)
                my = int((hands[0].palm_center[1] + hands[1].palm_center[1]) * 0.5 * h)
                self.trigger_ripple(mx, my, color=(0, 255, 160), max_radius=120, now=ts)

        self._prev_gesture = gesture_name

    def render(
        self,
        frame: np.ndarray,
        hands: List[HandData],
        frame_margin: float = 0.14,
        mode_text: str = "MOUSE",
        gesture_name: str = "IDLE",
        hold_progress: float = 0.0,
        dragging: bool = False,
        now: Optional[float] = None,
    ) -> None:
        """Render animated sci-fi overlays directly onto the BGR frame."""
        ts = time.monotonic() if now is None else now
        h, w = frame.shape[:2]

        self._draw_corner_brackets(frame, w, h, frame_margin, ts)
        self._draw_scanline(frame, w, h, frame_margin, ts)
        self._draw_palm_arc_reactors(frame, hands, w, h, ts)
        self._draw_finger_trail(frame, ts, dragging)
        self._draw_fingertip_reticle(frame, hands, gesture_name, dragging, ts)
        self._draw_merge_energy_beam(frame, hands, w, h, hold_progress, ts)
        self._draw_ripples(frame, ts)
        self._draw_level_gauge(frame, w, h, mode_text)
        self._draw_toast(frame, w, h, ts)
        self._draw_shutter_flash(frame, ts)

    def _draw_corner_brackets(
        self, frame: np.ndarray, w: int, h: int, margin: float, ts: float
    ) -> None:
        mx = int(w * margin)
        my = int(h * margin)
        x2, y2 = w - mx, h - my
        pulse = 0.65 + 0.35 * math.sin(ts * 3.0)
        color = (int(220 * pulse), int(200 * pulse), 35)
        arm = 24
        for cx, cy, sx, sy in (
            (mx, my, 1, 1),
            (x2, my, -1, 1),
            (mx, y2, 1, -1),
            (x2, y2, -1, -1),
        ):
            cv2.line(frame, (cx, cy), (cx + sx * arm, cy), color, 2, cv2.LINE_AA)
            cv2.line(frame, (cx, cy), (cx, cy + sy * arm), color, 2, cv2.LINE_AA)

    def _draw_scanline(
        self, frame: np.ndarray, w: int, h: int, margin: float, ts: float
    ) -> None:
        mx = int(w * margin)
        my = int(h * margin)
        span = max(h - 2 * my, 1)
        y = my + int(((ts * 0.28) % 1.0) * span)
        cv2.line(frame, (mx + 6, y), (w - mx - 6, y), (70, 140, 170), 1, cv2.LINE_AA)

    def _draw_palm_arc_reactors(
        self, frame: np.ndarray, hands: List[HandData], w: int, h: int, ts: float
    ) -> None:
        ang1 = int((ts * 120.0) % 360)
        ang2 = int((-ts * 180.0) % 360)
        for hand in hands:
            cx = int(hand.palm_center[0] * w)
            cy = int(hand.palm_center[1] * h)
            base_color = (255, 210, 40) if hand.handedness == "Right" else (210, 140, 255)
            for offset in (0, 120, 240):
                cv2.ellipse(
                    frame,
                    (cx, cy),
                    (22, 22),
                    ang1 + offset,
                    0,
                    70,
                    base_color,
                    2,
                    cv2.LINE_AA,
                )
            for offset in (0, 180):
                cv2.ellipse(
                    frame,
                    (cx, cy),
                    (13, 13),
                    ang2 + offset,
                    0,
                    110,
                    (0, 255, 220),
                    1,
                    cv2.LINE_AA,
                )
            cv2.circle(frame, (cx, cy), 3, (220, 255, 255), -1, cv2.LINE_AA)

    def _draw_finger_trail(self, frame: np.ndarray, ts: float, dragging: bool) -> None:
        while self._trail and (ts - self._trail[0][2]) > 0.35:
            self._trail.popleft()
        pts = list(self._trail)
        if len(pts) < 2:
            return
        n = len(pts)
        for i in range(1, n):
            fade = i / n
            color = (0, int(255 * fade), int(140 * fade)) if dragging else (int(255 * fade), int(225 * fade), 20)
            thickness = max(1, int(5 * fade))
            cv2.line(frame, (pts[i - 1][0], pts[i - 1][1]), (pts[i][0], pts[i][1]), color, thickness, cv2.LINE_AA)

    def _draw_fingertip_reticle(
        self,
        frame: np.ndarray,
        hands: List[HandData],
        gesture_name: str,
        dragging: bool,
        ts: float,
    ) -> None:
        if not hands or gesture_name not in ("CURSOR", "DRAGGING", "KEYBOARD_CURSOR", "LEFT_CLICK", "DOUBLE_CLICK"):
            return
        ix, iy = hands[0].pixel_landmarks[INDEX_TIP]
        color = (0, 255, 140) if dragging else (0, 235, 255)
        radius = 14 if dragging else int(11 + 2.5 * math.sin(ts * 8.0))
        cv2.circle(frame, (ix, iy), radius, color, 2, cv2.LINE_AA)
        rot = ts * 2.5
        for k in range(4):
            a = rot + k * (math.pi / 2)
            x1 = int(ix + math.cos(a) * (radius + 2))
            y1 = int(iy + math.sin(a) * (radius + 2))
            x2 = int(ix + math.cos(a) * (radius + 7))
            y2 = int(iy + math.sin(a) * (radius + 7))
            cv2.line(frame, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)

    def _draw_merge_energy_beam(
        self,
        frame: np.ndarray,
        hands: List[HandData],
        w: int,
        h: int,
        hold_progress: float,
        ts: float,
    ) -> None:
        if len(hands) < 2 or hands[0].total_fingers_up < 3 or hands[1].total_fingers_up < 3:
            return
        p1 = (int(hands[0].palm_center[0] * w), int(hands[0].palm_center[1] * h))
        p2 = (int(hands[1].palm_center[0] * w), int(hands[1].palm_center[1] * h))

        p = max(0.0, min(hold_progress, 1.0))
        beam_color = (int(255 - 175 * p), int(230 + 25 * p), int(110 * p))
        cv2.line(frame, p1, p2, beam_color, 3, cv2.LINE_AA)

        dx, dy = p2[0] - p1[0], p2[1] - p1[1]
        t_orb = (ts * 1.8) % 1.0
        for s in (0.5 * t_orb, 1.0 - 0.5 * t_orb):
            ox = int(p1[0] + dx * s)
            oy = int(p1[1] + dy * s)
            cv2.circle(frame, (ox, oy), 5, (230, 255, 255), -1, cv2.LINE_AA)

        mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
        label = "CLAP TO MERGE" if p < 0.08 else f"MERGE {int(p * 100)}%"
        cv2.putText(frame, label, (mid[0] - 58, mid[1] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.54, beam_color, 2, cv2.LINE_AA)

    def _draw_ripples(self, frame: np.ndarray, ts: float) -> None:
        alive: List[_Ripple] = []
        for r in self._ripples:
            age = ts - r.start_t
            if age >= r.duration:
                continue
            alive.append(r)
            frac = age / r.duration
            rad = max(4, int(r.max_radius * frac))
            fade = 1.0 - frac
            col = (int(r.color[0] * fade), int(r.color[1] * fade), int(r.color[2] * fade))
            thick = max(1, int(3 * fade))
            cv2.circle(frame, (r.x, r.y), rad, col, thick, cv2.LINE_AA)
        self._ripples = alive

    def _draw_level_gauge(self, frame: np.ndarray, w: int, h: int, mode_text: str) -> None:
        if mode_text not in ("VOLUME", "BRIGHTNESS") or self._level_percent is None:
            return
        cx, cy = w - 64, h - 68
        val = max(0, min(100, self._level_percent))
        cv2.circle(frame, (cx, cy), 34, (30, 45, 65), 6, cv2.LINE_AA)
        sweep = int(360 * (val / 100.0))
        gauge_color = (0, 235, 255) if mode_text == "VOLUME" else (60, 220, 255)
        if sweep > 0:
            cv2.ellipse(frame, (cx, cy), (34, 34), -90, 0, sweep, gauge_color, 6, cv2.LINE_AA)
        cv2.putText(frame, f"{val}%", (cx - 20, cy + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (235, 250, 255), 2, cv2.LINE_AA)
        cv2.putText(frame, mode_text[:3], (cx - 14, cy - 42), cv2.FONT_HERSHEY_SIMPLEX, 0.42, gauge_color, 1, cv2.LINE_AA)

    def _draw_toast(self, frame: np.ndarray, w: int, h: int, ts: float) -> None:
        if self._toast is None:
            return
        age = ts - self._toast.start_t
        if age >= self._toast.duration:
            self._toast = None
            return
        slide = min(1.0, age / 0.18)
        fade = min(1.0, (self._toast.duration - age) / 0.35)
        alpha = slide * fade
        text = self._toast.text
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        bw = tw + 34
        bh = th + 20
        bx = max(10, (w - bw) // 2)
        by = int(h - 18 - bh * slide)

        sub = frame[by : by + bh, bx : bx + bw]
        if sub.size > 0:
            bg = np.full_like(sub, (18, 28, 44))
            cv2.addWeighted(bg, 0.78 * alpha, sub, 1.0 - 0.78 * alpha, 0, sub)
        col = (
            int(self._toast.color[0] * fade),
            int(self._toast.color[1] * fade),
            int(self._toast.color[2] * fade),
        )
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), col, 2)
        cv2.putText(frame, text, (bx + 17, by + bh - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (235, 250, 255), 2, cv2.LINE_AA)

    def _draw_shutter_flash(self, frame: np.ndarray, ts: float) -> None:
        if ts >= self._flash_until:
            return
        remaining = (self._flash_until - ts) / 0.24
        alpha = max(0.0, min(remaining * 0.55, 0.55))
        if alpha > 0.02:
            white = np.full_like(frame, 255)
            cv2.addWeighted(white, alpha, frame, 1.0 - alpha, 0, frame)
