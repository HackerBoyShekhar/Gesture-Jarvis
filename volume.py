"""System volume control via PyCaw (CoreAudio) with Windows virtual-key fallback."""

from __future__ import annotations

import time
from typing import Optional

from mouse_control import MouseController


class VolumeController:
    """Controls Windows master volume using PyCaw if available, else SendInput volume keys."""

    def __init__(self, mouse: Optional[MouseController] = None, dry_run: bool = False) -> None:
        self.mouse = mouse or MouseController(dry_run=dry_run)
        self.dry_run = dry_run
        self._endpoint = None
        self._current_percent: int = 50
        self._last_update_time: float = 0.0
        self._init_pycaw()

    def _init_pycaw(self) -> None:
        try:
            from pycaw.pycaw import AudioUtilities  # type: ignore

            devices = AudioUtilities.GetSpeakers()
            if hasattr(devices, "EndpointVolume"):
                # pycaw >= 2024 AudioDevice wrapper
                self._endpoint = devices.EndpointVolume
            else:
                from ctypes import POINTER, cast  # type: ignore
                from comtypes import CLSCTX_ALL  # type: ignore
                from pycaw.pycaw import IAudioEndpointVolume  # type: ignore

                interface = devices.Activate(IAudioEndpointVolume._iid_, CLSCTX_ALL, None)
                self._endpoint = cast(interface, POINTER(IAudioEndpointVolume))
            self._current_percent = int(round(self._endpoint.GetMasterVolumeLevelScalar() * 100))
        except Exception:
            self._endpoint = None

    def get_volume(self) -> int:
        """Return current volume percentage [0, 100]."""
        if self._endpoint is not None:
            try:
                self._current_percent = int(round(self._endpoint.GetMasterVolumeLevelScalar() * 100))
            except Exception:
                pass
        return self._current_percent

    def set_volume(self, percent: int) -> int:
        """Set system master volume to [0, 100] percent."""
        target = max(0, min(100, int(round(percent))))
        if self.dry_run:
            self._current_percent = target
            return target

        if self._endpoint is not None:
            try:
                self._endpoint.SetMasterVolumeLevelScalar(target / 100.0, None)
                self._current_percent = target
                return target
            except Exception:
                pass

        # Fallback: Windows volume keys change volume in ~2% increments per press
        diff = target - self._current_percent
        steps = int(round(abs(diff) / 2.0))
        if steps > 0:
            key = "volume_up" if diff > 0 else "volume_down"
            for _ in range(min(steps, 50)):
                self.mouse.press_key(key)
        self._current_percent = target
        return target

    def change_volume(self, delta_percent: int) -> int:
        """Increase or decrease volume by delta_percent."""
        return self.set_volume(self.get_volume() + delta_percent)

    def mute_toggle(self) -> str:
        """Toggle mute state."""
        if not self.dry_run:
            if self._endpoint is not None:
                try:
                    muted = bool(self._endpoint.GetMute())
                    self._endpoint.SetMute(0 if muted else 1, None)
                    return "Unmuted" if muted else "Muted"
                except Exception:
                    pass
            self.mouse.press_key("volume_mute")
        return "Toggled Mute"

    def set_from_pinch_ratio(
        self,
        thumb_index_ratio: float,
        min_ratio: float = 0.22,
        max_ratio: float = 1.35,
        min_interval: float = 0.08,
    ) -> Optional[int]:
        """Map scale-normalized thumb-index distance to [0, 100] volume percentage."""
        now = time.monotonic()
        if (now - self._last_update_time) < min_interval:
            return None
        self._last_update_time = now
        norm = (thumb_index_ratio - min_ratio) / max(max_ratio - min_ratio, 1e-4)
        norm = max(0.0, min(1.0, norm))
        return self.set_volume(int(round(norm * 100)))
