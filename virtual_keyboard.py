"""Non-focus-stealing floating Virtual Keyboard controlled by cursor or hand gestures."""

from __future__ import annotations

import ctypes
import sys
import tkinter as tk
from typing import Callable, Dict, List, Optional, Tuple

from mouse_control import MouseController


KEY_ROWS: List[List[str]] = [
    ["1", "2", "3", "4", "5", "6", "7", "8", "9", "0", "BACK"],
    ["Q", "W", "E", "R", "T", "Y", "U", "I", "O", "P"],
    ["A", "S", "D", "F", "G", "H", "J", "K", "L", "ENTER"],
    ["SHIFT", "Z", "X", "C", "V", "B", "N", "M", ",", "."],
    ["SPACE", "CLOSE"],
]


class VirtualKeyboardWindow:
    """Always-on-top floating QWERTY keyboard supporting gesture cursor hover & pinch typing."""

    def __init__(
        self,
        parent: tk.Misc,
        mouse: MouseController,
        on_close: Optional[Callable[[], None]] = None,
    ) -> None:
        self.parent = parent
        self.mouse = mouse
        self.on_close = on_close
        self.shift_active = False
        self._window: Optional[tk.Toplevel] = None
        self._buttons: Dict[str, Tuple[tk.Button, str]] = {}
        self._hovered_key: Optional[str] = None

    @property
    def is_visible(self) -> bool:
        return self._window is not None and bool(self._window.winfo_exists())

    def show(self) -> None:
        if self.is_visible:
            return
        win = tk.Toplevel(self.parent)
        win.title("JARVIS Virtual Keyboard")
        win.configure(bg="#0b1220")
        win.attributes("-topmost", True)
        win.attributes("-alpha", 0.92)
        win.resizable(False, False)

        # Position near bottom center of screen
        sw = win.winfo_screenwidth()
        sh = win.winfo_screenheight()
        width, height = 760, 290
        x = max(0, (sw - width) // 2)
        y = max(0, sh - height - 60)
        win.geometry(f"{width}x{height}+{x}+{y}")
        win.protocol("WM_DELETE_WINDOW", self.hide)

        self._buttons.clear()
        container = tk.Frame(win, bg="#0b1220", padx=8, pady=8)
        container.pack(fill=tk.BOTH, expand=True)

        for r_idx, row in enumerate(KEY_ROWS):
            row_frame = tk.Frame(container, bg="#0b1220")
            row_frame.pack(fill=tk.X, pady=3)
            for label in row:
                btn_width = 18 if label == "SPACE" else (8 if len(label) > 1 else 5)
                bg_color = "#1e3a5f" if len(label) > 1 else "#132238"
                btn = tk.Button(
                    row_frame,
                    text=label,
                    width=btn_width,
                    height=2,
                    bg=bg_color,
                    fg="#7ef9ff",
                    activebackground="#00bcd4",
                    activeforeground="#050b14",
                    relief=tk.FLAT,
                    font=("Consolas", 10, "bold"),
                    command=lambda k=label: self._trigger_key(k),
                )
                btn.pack(side=tk.LEFT, expand=(label == "SPACE"), fill=tk.X if label == "SPACE" else tk.NONE, padx=3)
                self._buttons[f"{r_idx}_{label}"] = (btn, label)

        self._window = win
        win.update_idletasks()
        self._apply_no_activate(win)

    def _apply_no_activate(self, win: tk.Toplevel) -> None:
        """Prevent keyboard window from stealing focus on Windows when clicked."""
        if not sys.platform.startswith("win"):
            return
        try:
            GWL_EXSTYLE = -20
            WS_EX_NOACTIVATE = 0x08000000
            WS_EX_TOPMOST = 0x00000008
            hwnd = ctypes.windll.user32.GetParent(win.winfo_id())
            if not hwnd:
                hwnd = win.winfo_id()
            style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
            ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style | WS_EX_NOACTIVATE | WS_EX_TOPMOST)
        except Exception:
            pass

    def hide(self) -> None:
        if self._window is not None:
            try:
                self._window.destroy()
            except Exception:
                pass
            self._window = None
            self._buttons.clear()
            self._hovered_key = None
            if self.on_close is not None:
                self.on_close()

    def toggle(self) -> bool:
        if self.is_visible:
            self.hide()
            return False
        self.show()
        return True

    def _trigger_key(self, label: str) -> None:
        if label == "CLOSE":
            self.hide()
            return
        if label == "SHIFT":
            self.shift_active = not self.shift_active
            self._refresh_key_styles()
            return
        if label == "SPACE":
            self.mouse.press_key("space")
            return
        if label == "BACK":
            self.mouse.press_key("backspace")
            return
        if label == "ENTER":
            self.mouse.press_key("enter")
            return

        ch = label.upper() if self.shift_active else label.lower()
        self.mouse.type_text(ch)
        if self.shift_active:
            self.shift_active = False
            self._refresh_key_styles()

    def _refresh_key_styles(self) -> None:
        for key_id, (btn, label) in self._buttons.items():
            if key_id == self._hovered_key:
                btn.configure(bg="#00bcd4", fg="#050b14")
            elif label == "SHIFT" and self.shift_active:
                btn.configure(bg="#00838f", fg="#ffffff")
            else:
                btn.configure(bg="#1e3a5f" if len(label) > 1 else "#132238", fg="#7ef9ff")

    def hit_test(self, screen_x: int, screen_y: int) -> Optional[str]:
        """Highlight whichever virtual key lies under (screen_x, screen_y), if any."""
        if not self.is_visible or self._window is None:
            return None
        matched_id: Optional[str] = None
        matched_label: Optional[str] = None
        for key_id, (btn, label) in self._buttons.items():
            bx = btn.winfo_rootx()
            by = btn.winfo_rooty()
            bw = btn.winfo_width()
            bh = btn.winfo_height()
            if bx <= screen_x <= bx + bw and by <= screen_y <= by + bh:
                matched_id = key_id
                matched_label = label
                break
        if matched_id != self._hovered_key:
            self._hovered_key = matched_id
            self._refresh_key_styles()
        return matched_label

    def press_at(self, screen_x: int, screen_y: int) -> Optional[str]:
        """Trigger the virtual key under (screen_x, screen_y) when pinched."""
        label = self.hit_test(screen_x, screen_y)
        if label is not None:
            self._trigger_key(label)
        return label
