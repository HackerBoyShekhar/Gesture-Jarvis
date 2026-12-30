"""Always-on-top, translucent, click-through Mini-HUD overlay for desktop-wide feedback."""

from __future__ import annotations

import ctypes
import sys
import tkinter as tk
from typing import Optional


class MiniHudOverlay:
    """Floating non-activating pill showing Mode, Gesture/Voice status, and Hold/Dwell progress."""

    def __init__(self, parent: tk.Misc) -> None:
        self.parent = parent
        self._win: Optional[tk.Toplevel] = None
        self._lbl_mode: Optional[tk.Label] = None
        self._lbl_status: Optional[tk.Label] = None
        self._prog_canvas: Optional[tk.Canvas] = None
        self._last_state: tuple = ("", "", -1)

    @property
    def is_visible(self) -> bool:
        return self._win is not None and bool(self._win.winfo_exists())

    def show(self) -> None:
        if self.is_visible:
            return
        win = tk.Toplevel(self.parent)
        win.overrideredirect(True)
        win.configure(bg="#08111f")
        win.attributes("-topmost", True)
        win.attributes("-alpha", 0.86)

        sw = win.winfo_screenwidth()
        width, height = 340, 44
        x = max(0, (sw - width) // 2)
        y = 10
        win.geometry(f"{width}x{height}+{x}+{y}")

        frame = tk.Frame(win, bg="#08111f", highlightbackground="#00e5ff", highlightthickness=1)
        frame.pack(fill=tk.BOTH, expand=True)

        top = tk.Frame(frame, bg="#08111f")
        top.pack(fill=tk.X, padx=10, pady=(4, 2))

        self._lbl_mode = tk.Label(
            top,
            text="JARVIS // MOUSE",
            bg="#08111f",
            fg="#00e5ff",
            font=("Consolas", 9, "bold"),
        )
        self._lbl_mode.pack(side=tk.LEFT)

        self._lbl_status = tk.Label(
            top,
            text="READY",
            bg="#08111f",
            fg="#e6f7ff",
            font=("Consolas", 9),
        )
        self._lbl_status.pack(side=tk.RIGHT)

        self._prog_canvas = tk.Canvas(frame, height=4, bg="#102033", highlightthickness=0)
        self._prog_canvas.pack(fill=tk.X, padx=8, pady=(0, 4))

        self._win = win
        win.update_idletasks()
        self._make_click_through(win)

    def _make_click_through(self, win: tk.Toplevel) -> None:
        if not sys.platform.startswith("win"):
            return
        try:
            GWL_EXSTYLE = -20
            WS_EX_LAYERED = 0x00080000
            WS_EX_TRANSPARENT = 0x00000020
            WS_EX_NOACTIVATE = 0x08000000
            WS_EX_TOPMOST = 0x00000008
            WS_EX_TOOLWINDOW = 0x00000080
            hwnd = ctypes.windll.user32.GetParent(win.winfo_id()) or win.winfo_id()
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(
                hwnd,
                GWL_EXSTYLE,
                style | WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_NOACTIVATE | WS_EX_TOPMOST | WS_EX_TOOLWINDOW,
            )
        except Exception:
            pass

    def update_state(self, mode_text: str, status_text: str, progress: float = 0.0) -> None:
        if not self.is_visible or self._lbl_mode is None or self._lbl_status is None or self._prog_canvas is None:
            return
        pct = int(max(0.0, min(progress, 1.0)) * 100)
        state = (mode_text, status_text[:24], pct)
        if state == self._last_state:
            return
        self._last_state = state

        self._lbl_mode.configure(text=f"JARVIS // {mode_text}")
        self._lbl_status.configure(text=status_text[:24])
        self._prog_canvas.delete("all")
        if pct > 2:
            w = max(self._prog_canvas.winfo_width(), 320)
            fill_w = int(w * (pct / 100.0))
            col = "#00ffaa" if pct >= 95 else "#00e5ff"
            self._prog_canvas.create_rectangle(0, 0, fill_w, 4, fill=col, outline="")

    def hide(self) -> None:
        if self._win is not None:
            try:
                self._win.destroy()
            except Exception:
                pass
            self._win = None
            self._lbl_mode = None
            self._lbl_status = None
            self._prog_canvas = None
            self._last_state = ("", "", -1)
