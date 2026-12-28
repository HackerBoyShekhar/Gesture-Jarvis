"""Screen brightness control via screen_brightness_control or Windows WMI fallback."""

from __future__ import annotations

import subprocess
import sys
import time
from typing import Optional

try:
    import screen_brightness_control as sbc  # type: ignore
except Exception:
    sbc = None


class BrightnessController:
    """Controls Windows display brightness using SBC or native WMI."""

    def __init__(self, dry_run: bool = False) -> None:
        self.dry_run = dry_run
        self._current_percent: int = 70
        self._last_update_time: float = 0.0
        self._init_current()

    def _init_current(self) -> None:
        try:
            if sbc is not None:
                vals = sbc.get_brightness()
                if isinstance(vals, list) and vals:
                    self._current_percent = int(vals[0])
                elif isinstance(vals, (int, float)):
                    self._current_percent = int(vals)
        except Exception:
            pass

    def get_brightness(self) -> int:
        """Return current display brightness percentage [0, 100]."""
        if sbc is not None and not self.dry_run:
            try:
                vals = sbc.get_brightness()
                if isinstance(vals, list) and vals:
                    self._current_percent = int(vals[0])
                elif isinstance(vals, (int, float)):
                    self._current_percent = int(vals)
            except Exception:
                pass
        return self._current_percent

    def set_brightness(self, percent: int) -> int:
        """Set display brightness [0, 100]."""
        target = max(0, min(100, int(round(percent))))
        self._current_percent = target
        if self.dry_run:
            return target

        if sbc is not None:
            try:
                sbc.set_brightness(target)
                return target
            except Exception:
                pass

        if sys.platform.startswith("win"):
            try:
                cmd = (
                    "(Get-WmiObject -Namespace root/WMI -Class WmiMonitorBrightnessMethods)"
                    f".WmiSetBrightness(1, {target})"
                )
                subprocess.Popen(
                    ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", cmd],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except Exception:
                pass
        return target

    def change_brightness(self, delta_percent: int) -> int:
        """Adjust brightness relatively by delta_percent."""
        return self.set_brightness(self.get_brightness() + delta_percent)

    def set_from_hand_height(
        self,
        norm_y: float,
        top_y: float = 0.18,
        bottom_y: float = 0.82,
        min_interval: float = 0.15,
    ) -> Optional[int]:
        """Map hand vertical position (higher hand = higher brightness) to [0, 100]%."""
        now = time.monotonic()
        if (now - self._last_update_time) < min_interval:
            return None
        self._last_update_time = now
        ratio = (bottom_y - norm_y) / max(bottom_y - top_y, 1e-4)
        ratio = max(0.0, min(1.0, ratio))
        return self.set_brightness(int(round(ratio * 100)))
