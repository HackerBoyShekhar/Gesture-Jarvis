"""Gesture-driven Left Click, Double Click, and File Drag-and-Drop state machine."""

from __future__ import annotations

import math
import time
from enum import Enum, auto
from typing import Optional, Tuple

from mouse_control import MouseController


class DragState(Enum):
    IDLE = auto()
    PINCH_PENDING = auto()
    DRAGGING = auto()


class DragDropController:
    """Distinguishes tap (Left Click), rapid double-tap (Double Click), and hold-move (Drag & Drop)."""

    def __init__(
        self,
        mouse: MouseController,
        pinch_start_ratio: float = 0.30,
        pinch_release_ratio: float = 0.40,
        drag_hold_seconds: float = 0.42,
        drag_move_threshold_px: float = 14.0,
        double_click_window_seconds: float = 0.48,
    ) -> None:
        self.mouse = mouse
        self.pinch_start_ratio = pinch_start_ratio
        self.pinch_release_ratio = pinch_release_ratio
        self.drag_hold_seconds = drag_hold_seconds
        self.drag_move_threshold_px = drag_move_threshold_px
        self.double_click_window_seconds = double_click_window_seconds

        self.state: DragState = DragState.IDLE
        self._pinch_start_time: float = 0.0
        self._pinch_start_pos: Tuple[int, int] = (0, 0)
        self._last_tap_time: float = 0.0
        self._last_tap_pos: Tuple[int, int] = (0, 0)

    @property
    def is_dragging(self) -> bool:
        return self.state == DragState.DRAGGING

    def update(
        self,
        thumb_index_ratio: float,
        cursor_pos: Tuple[int, int],
        now: Optional[float] = None,
    ) -> Optional[str]:
        """Advance pinch/drag state machine; returns an event name if an action occurred."""
        ts = time.monotonic() if now is None else now

        if self.state == DragState.IDLE:
            if thumb_index_ratio <= self.pinch_start_ratio:
                self.state = DragState.PINCH_PENDING
                self._pinch_start_time = ts
                self._pinch_start_pos = cursor_pos
                return "pinch_start"
            return None

        if self.state == DragState.PINCH_PENDING:
            # Released quickly -> Click or Double Click
            if thumb_index_ratio >= self.pinch_release_ratio:
                self.state = DragState.IDLE
                is_double = (ts - self._last_tap_time) <= self.double_click_window_seconds
                if is_double:
                    # Snap slightly drifted hand back to Tap 1's pixel so Windows always opens the file/folder
                    tap_dist = math.hypot(
                        cursor_pos[0] - self._last_tap_pos[0],
                        cursor_pos[1] - self._last_tap_pos[1],
                    )
                    if tap_dist <= 55.0:
                        self.mouse.set_cursor_pos(*self._last_tap_pos)
                    self.mouse.left_click()
                    self._last_tap_time = 0.0
                    return "double_click"
                self.mouse.left_click()
                self._last_tap_time = ts
                self._last_tap_pos = cursor_pos
                return "left_click"

            # Held long enough or moved significantly -> Start Drag & Drop
            held = ts - self._pinch_start_time
            moved = math.hypot(
                cursor_pos[0] - self._pinch_start_pos[0],
                cursor_pos[1] - self._pinch_start_pos[1],
            )
            if held >= self.drag_hold_seconds or moved >= self.drag_move_threshold_px:
                self.state = DragState.DRAGGING
                self.mouse.mouse_down()
                return "drag_start"
            return None

        if self.state == DragState.DRAGGING:
            if thumb_index_ratio >= self.pinch_release_ratio:
                self.state = DragState.IDLE
                self.mouse.mouse_up()
                return "drop"
            return "dragging"

        return None

    def cancel(self) -> None:
        """Safely release held mouse button if hand tracking is lost mid-drag."""
        if self.state == DragState.DRAGGING:
            self.mouse.mouse_up()
        self.state = DragState.IDLE
