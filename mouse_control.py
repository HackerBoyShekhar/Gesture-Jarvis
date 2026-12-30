"""DPI-aware Windows mouse, keyboard, and hotkey controller with adaptive smoothing."""

from __future__ import annotations

import ctypes
import math
import sys
import time
from ctypes import wintypes
from typing import Dict, Optional, Sequence, Tuple

try:
    import pyautogui  # type: ignore
    pyautogui.FAILSAFE = False
except Exception:
    pyautogui = None


IS_WINDOWS = sys.platform.startswith("win")

if IS_WINDOWS:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

    user32 = ctypes.windll.user32

    INPUT_MOUSE = 0
    INPUT_KEYBOARD = 1

    MOUSEEVENTF_MOVE = 0x0001
    MOUSEEVENTF_LEFTDOWN = 0x0002
    MOUSEEVENTF_LEFTUP = 0x0004
    MOUSEEVENTF_RIGHTDOWN = 0x0008
    MOUSEEVENTF_RIGHTUP = 0x0010
    MOUSEEVENTF_WHEEL = 0x0800
    MOUSEEVENTF_ABSOLUTE = 0x8000

    KEYEVENTF_EXTENDEDKEY = 0x0001
    KEYEVENTF_KEYUP = 0x0002
    KEYEVENTF_UNICODE = 0x0004

    ULONG_PTR = ctypes.POINTER(ctypes.c_ulong)

    class MOUSEINPUT(ctypes.Structure):
        _fields_ = [
            ("dx", wintypes.LONG),
            ("dy", wintypes.LONG),
            ("mouseData", wintypes.DWORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class KEYBDINPUT(ctypes.Structure):
        _fields_ = [
            ("wVk", wintypes.WORD),
            ("wScan", wintypes.WORD),
            ("dwFlags", wintypes.DWORD),
            ("time", wintypes.DWORD),
            ("dwExtraInfo", ULONG_PTR),
        ]

    class HARDWAREINPUT(ctypes.Structure):
        _fields_ = [
            ("uMsg", wintypes.DWORD),
            ("wParamL", wintypes.WORD),
            ("wParamH", wintypes.WORD),
        ]

    class _INPUT_UNION(ctypes.Union):
        _fields_ = [
            ("mi", MOUSEINPUT),
            ("ki", KEYBDINPUT),
            ("hi", HARDWAREINPUT),
        ]

    class INPUT(ctypes.Structure):
        _fields_ = [
            ("type", wintypes.DWORD),
            ("union", _INPUT_UNION),
        ]


VK_MAP: Dict[str, int] = {
    "ctrl": 0x11,
    "control": 0x11,
    "alt": 0x12,
    "shift": 0x10,
    "win": 0x5B,
    "lwin": 0x5B,
    "tab": 0x09,
    "enter": 0x0D,
    "return": 0x0D,
    "esc": 0x1B,
    "escape": 0x1B,
    "space": 0x20,
    "backspace": 0x08,
    "delete": 0x2E,
    "del": 0x2E,
    "up": 0x26,
    "down": 0x28,
    "left": 0x25,
    "right": 0x27,
    "volume_mute": 0xAD,
    "volume_down": 0xAE,
    "volume_up": 0xAF,
    "media_next": 0xB0,
    "media_prev": 0xB1,
    "media_stop": 0xB2,
    "media_play_pause": 0xB3,
    **{chr(c): c for c in range(ord("A"), ord("Z") + 1)},
    **{chr(c).lower(): c for c in range(ord("A"), ord("Z") + 1)},
    **{str(d): 0x30 + d for d in range(10)},
}


def get_screen_size() -> Tuple[int, int]:
    """Return physical primary monitor resolution (width, height)."""
    if IS_WINDOWS:
        return int(user32.GetSystemMetrics(0)), int(user32.GetSystemMetrics(1))
    if pyautogui is not None:
        w, h = pyautogui.size()
        return int(w), int(h)
    return 1920, 1080


class OneEuroFilter:
    """Velocity-adaptive low-pass filter eliminating tremor at rest while keeping fast sweeps snappy."""

    def __init__(self, min_cutoff: float = 1.2, beta: float = 0.035, d_cutoff: float = 1.0) -> None:
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._dx_prev: float = 0.0
        self._t_prev: Optional[float] = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
        return 1.0 / (1.0 + tau / max(dt, 1e-4))

    def filter(self, value: float, now: Optional[float] = None) -> float:
        ts = time.monotonic() if now is None else now
        if self._t_prev is None or self._x_prev is None:
            self._x_prev = value
            self._dx_prev = 0.0
            self._t_prev = ts
            return value

        dt = max(ts - self._t_prev, 1e-4)
        self._t_prev = ts

        dx = (value - self._x_prev) / dt
        a_d = self._alpha(self.d_cutoff, dt)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        self._dx_prev = dx_hat

        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, dt)
        x_hat = a * value + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        return x_hat

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None


class MouseController:
    """Smooth gesture-to-cursor controller with One-Euro filter and Windows input dispatcher."""

    def __init__(
        self,
        frame_margin: float = 0.14,
        smoothing_min: float = 0.22,
        smoothing_max: float = 0.65,
        deadzone_px: float = 2.5,
        dry_run: bool = False,
        frame_margin_top: Optional[float] = None,
        frame_margin_bottom: Optional[float] = None,
    ) -> None:
        self.frame_margin = frame_margin
        self.frame_margin_top = frame_margin if frame_margin_top is None else frame_margin_top
        self.frame_margin_bottom = frame_margin if frame_margin_bottom is None else frame_margin_bottom
        self.smoothing_min = smoothing_min
        self.smoothing_max = smoothing_max
        self.deadzone_px = deadzone_px
        self.dry_run = dry_run

        self.screen_width, self.screen_height = get_screen_size()
        self._curr_x: float = self.screen_width / 2.0
        self._curr_y: float = self.screen_height / 2.0
        self._initialized = False
        self._is_mouse_down = False
        self._filter_x = OneEuroFilter(min_cutoff=1.1, beta=0.03)
        self._filter_y = OneEuroFilter(min_cutoff=1.1, beta=0.03)

    @property
    def current_pos(self) -> Tuple[int, int]:
        """Return the last tracked/smoothed cursor pixel position."""
        return int(round(self._curr_x)), int(round(self._curr_y))

    def map_normalized_to_screen(self, nx: float, ny: float) -> Tuple[int, int]:
        """Map normalized camera coords [0,1] using ergonomic margins onto screen pixels."""
        mx = max(0.0, min(self.frame_margin, 0.45))
        mt = max(0.0, min(self.frame_margin_top, 0.45))
        mb = max(0.0, min(self.frame_margin_bottom, 0.45))
        span_x = max(1.0 - 2.0 * mx, 1e-4)
        span_y = max(1.0 - mt - mb, 1e-4)
        rx = min(max((nx - mx) / span_x, 0.0), 1.0)
        ry = min(max((ny - mt) / span_y, 0.0), 1.0)
        tx = int(round(rx * (self.screen_width - 1)))
        ty = int(round(ry * (self.screen_height - 1)))
        return tx, ty

    def move_to_normalized(self, nx: float, ny: float) -> Tuple[int, int]:
        """Smoothly move cursor to normalized camera coordinates using One-Euro + deadzone."""
        tx, ty = self.map_normalized_to_screen(nx, ny)
        now = time.monotonic()
        if not self._initialized:
            self._curr_x = self._filter_x.filter(float(tx), now)
            self._curr_y = self._filter_y.filter(float(ty), now)
            self._initialized = True
        else:
            dist = math.hypot(tx - self._curr_x, ty - self._curr_y)
            if dist < self.deadzone_px:
                return int(round(self._curr_x)), int(round(self._curr_y))
            fx = self._filter_x.filter(float(tx), now)
            fy = self._filter_y.filter(float(ty), now)
            # Blend slightly with velocity cap so jitter stays minimal
            speed_factor = min(dist / 150.0, 1.0)
            alpha = self.smoothing_min + (self.smoothing_max - self.smoothing_min) * speed_factor
            self._curr_x += (fx - self._curr_x) * max(alpha, 0.45)
            self._curr_y += (fy - self._curr_y) * max(alpha, 0.45)

        px = int(round(self._curr_x))
        py = int(round(self._curr_y))
        self.set_cursor_pos(px, py)
        return px, py

    def set_cursor_pos(self, x: int, y: int) -> None:
        """Immediately move system cursor to pixel coordinates (x, y)."""
        if self.dry_run:
            return
        if IS_WINDOWS:
            user32.SetCursorPos(int(x), int(y))
        elif pyautogui is not None:
            pyautogui.moveTo(x, y, _pause=False)

    def get_cursor_pos(self) -> Tuple[int, int]:
        """Return current cursor pixel coordinates."""
        if self.dry_run or not IS_WINDOWS:
            return int(round(self._curr_x)), int(round(self._curr_y))
        pt = wintypes.POINT()
        user32.GetCursorPos(ctypes.byref(pt))
        return int(pt.x), int(pt.y)

    def _send_mouse_event(self, flags: int, mouse_data: int = 0) -> None:
        if self.dry_run:
            return
        if IS_WINDOWS:
            inp = INPUT(
                type=INPUT_MOUSE,
                union=_INPUT_UNION(
                    mi=MOUSEINPUT(
                        dx=0,
                        dy=0,
                        mouseData=mouse_data,
                        dwFlags=flags,
                        time=0,
                        dwExtraInfo=None,
                    )
                ),
            )
            user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        elif pyautogui is not None:
            if flags & MOUSEEVENTF_LEFTDOWN:
                pyautogui.mouseDown(button="left", _pause=False)
            elif flags & MOUSEEVENTF_LEFTUP:
                pyautogui.mouseUp(button="left", _pause=False)
            elif flags & MOUSEEVENTF_RIGHTDOWN:
                pyautogui.mouseDown(button="right", _pause=False)
            elif flags & MOUSEEVENTF_RIGHTUP:
                pyautogui.mouseUp(button="right", _pause=False)

    def left_click(self) -> None:
        if not self.dry_run and IS_WINDOWS:
            self._send_mouse_event(MOUSEEVENTF_LEFTDOWN)
            self._send_mouse_event(MOUSEEVENTF_LEFTUP)
        elif not self.dry_run and pyautogui is not None:
            pyautogui.click(button="left", _pause=False)

    def double_click(self) -> None:
        if not self.dry_run and IS_WINDOWS:
            self.left_click()
            time.sleep(0.05)
            self.left_click()
        elif not self.dry_run and pyautogui is not None:
            pyautogui.doubleClick(_pause=False)

    def right_click(self) -> None:
        if not self.dry_run and IS_WINDOWS:
            self._send_mouse_event(MOUSEEVENTF_RIGHTDOWN)
            self._send_mouse_event(MOUSEEVENTF_RIGHTUP)
        elif not self.dry_run and pyautogui is not None:
            pyautogui.click(button="right", _pause=False)

    def mouse_down(self) -> None:
        if not self._is_mouse_down:
            self._is_mouse_down = True
            self._send_mouse_event(MOUSEEVENTF_LEFTDOWN)

    def mouse_up(self) -> None:
        if self._is_mouse_down:
            self._is_mouse_down = False
            self._send_mouse_event(MOUSEEVENTF_LEFTUP)

    def scroll(self, clicks: int) -> None:
        """Scroll vertically. Positive = up, negative = down."""
        if self.dry_run or clicks == 0:
            return
        if IS_WINDOWS:
            self._send_mouse_event(MOUSEEVENTF_WHEEL, mouse_data=int(clicks) & 0xFFFFFFFF)
        elif pyautogui is not None:
            pyautogui.scroll(clicks, _pause=False)

    def zoom(self, delta_steps: int) -> None:
        """Send Ctrl+Wheel zoom event (positive = zoom in, negative = zoom out)."""
        if self.dry_run or delta_steps == 0:
            return
        if IS_WINDOWS:
            ctrl_vk = VK_MAP["ctrl"]
            self._send_vk(ctrl_vk, key_up=False)
            try:
                self._send_mouse_event(MOUSEEVENTF_WHEEL, mouse_data=int(delta_steps * 120) & 0xFFFFFFFF)
            finally:
                self._send_vk(ctrl_vk, key_up=True)
        elif pyautogui is not None:
            pyautogui.keyDown("ctrl", _pause=False)
            try:
                pyautogui.scroll(delta_steps * 120, _pause=False)
            finally:
                pyautogui.keyUp("ctrl", _pause=False)

    def _send_vk(self, vk: int, key_up: bool = False) -> None:
        if self.dry_run:
            return
        flags = KEYEVENTF_KEYUP if key_up else 0
        if vk in (0x25, 0x26, 0x27, 0x28, 0x2E, 0x5B):
            flags |= KEYEVENTF_EXTENDEDKEY
        inp = INPUT(
            type=INPUT_KEYBOARD,
            union=_INPUT_UNION(
                ki=KEYBDINPUT(
                    wVk=vk,
                    wScan=0,
                    dwFlags=flags,
                    time=0,
                    dwExtraInfo=None,
                )
            ),
        )
        user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))

    def send_hotkey(self, *keys: str) -> None:
        """Press and release a key chord such as ('ctrl', 'c') or ('alt', 'tab')."""
        if self.dry_run or not keys:
            return
        if IS_WINDOWS:
            vks = [VK_MAP[k.lower()] for k in keys if k.lower() in VK_MAP]
            if not vks:
                return
            for vk in vks:
                self._send_vk(vk, key_up=False)
            time.sleep(0.03)
            for vk in reversed(vks):
                self._send_vk(vk, key_up=True)
        elif pyautogui is not None:
            pyautogui.hotkey(*keys, _pause=False)

    def press_key(self, key: str) -> None:
        """Tap a single named key or character."""
        if self.dry_run or not key:
            return
        low = key.lower()
        if low in VK_MAP and IS_WINDOWS:
            vk = VK_MAP[low]
            self._send_vk(vk, key_up=False)
            self._send_vk(vk, key_up=True)
        else:
            self.type_text(key)

    def type_text(self, text: str) -> None:
        """Type Unicode characters into the currently focused window."""
        if self.dry_run or not text:
            return
        if IS_WINDOWS:
            for ch in text:
                if ch == "\n":
                    self.press_key("enter")
                    continue
                if ch == "\b":
                    self.press_key("backspace")
                    continue
                code = ord(ch)
                down = INPUT(
                    type=INPUT_KEYBOARD,
                    union=_INPUT_UNION(
                        ki=KEYBDINPUT(wVk=0, wScan=code, dwFlags=KEYEVENTF_UNICODE, time=0, dwExtraInfo=None)
                    ),
                )
                up = INPUT(
                    type=INPUT_KEYBOARD,
                    union=_INPUT_UNION(
                        ki=KEYBDINPUT(
                            wVk=0,
                            wScan=code,
                            dwFlags=KEYEVENTF_UNICODE | KEYEVENTF_KEYUP,
                            time=0,
                            dwExtraInfo=None,
                        )
                    ),
                )
                user32.SendInput(1, ctypes.byref(down), ctypes.sizeof(INPUT))
                user32.SendInput(1, ctypes.byref(up), ctypes.sizeof(INPUT))
        elif pyautogui is not None:
            pyautogui.write(text, _pause=False)
