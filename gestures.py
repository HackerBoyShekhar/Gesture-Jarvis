"""Gesture recognition, temporal swipe detection, mode management, and action dispatch."""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Callable, Deque, Dict, List, Optional, Tuple

from app_launcher import AppLauncher
from brightness import BrightnessController
from config import AppConfig
from drag_drop import DragDropController, DragState
from file_manager import FileManager
from hand_tracking import HandData
from mouse_control import MouseController
from screenshot import ScreenshotManager
from volume import VolumeController


class InteractionMode(str, Enum):
    MOUSE = "MOUSE"
    VOLUME = "VOLUME"
    BRIGHTNESS = "BRIGHTNESS"
    MEDIA = "MEDIA"
    APPS = "APPS"
    KEYBOARD = "KEYBOARD"
    MISSION = "MISSION"


@dataclass
class GestureResult:
    """Result emitted by GestureEngine for a single processed frame."""

    mode: InteractionMode
    gesture_name: str = "IDLE"
    action_triggered: Optional[str] = None
    hold_progress: float = 0.0
    dragging: bool = False
    cursor_pos: Optional[Tuple[int, int]] = None


class GestureEngine:
    """Stateful gesture recognizer and desktop action orchestrator."""

    def __init__(
        self,
        config: AppConfig,
        mouse: Optional[MouseController] = None,
        file_manager: Optional[FileManager] = None,
        volume: Optional[VolumeController] = None,
        brightness: Optional[BrightnessController] = None,
        launcher: Optional[AppLauncher] = None,
        screenshot: Optional[ScreenshotManager] = None,
        on_toggle_keyboard: Optional[Callable[[], bool]] = None,
        on_keyboard_hover: Optional[Callable[[int, int], Optional[str]]] = None,
        on_keyboard_press: Optional[Callable[[int, int], Optional[str]]] = None,
        on_merge_folders: Optional[Callable[[], str]] = None,
        on_event: Optional[Callable[[str], None]] = None,
        custom_classifier: Optional[object] = None,
        on_custom_action: Optional[Callable[[str, str], str]] = None,
        on_mission_steer: Optional[Callable[[float, float], None]] = None,
        on_mission_zoom: Optional[Callable[[float], None]] = None,
        on_mission_reset: Optional[Callable[[], None]] = None,
        biometric_auth: Optional[object] = None,
        interlock: Optional[object] = None,
        on_mission_command: Optional[Callable[[str], None]] = None,
        blackbox: Optional[object] = None,
    ) -> None:
        self.config = config
        self.mouse = mouse or MouseController(
            frame_margin=config.frame_margin,
            smoothing_min=config.cursor_smoothing_min,
            smoothing_max=config.cursor_smoothing_max,
            deadzone_px=config.cursor_deadzone_px,
            dry_run=config.dry_run,
            frame_margin_top=getattr(config, "frame_margin_top", config.frame_margin),
            frame_margin_bottom=getattr(config, "frame_margin_bottom", config.frame_margin),
        )
        self.drag_drop = DragDropController(
            mouse=self.mouse,
            pinch_start_ratio=config.pinch_start_ratio,
            pinch_release_ratio=config.pinch_release_ratio,
            drag_hold_seconds=config.drag_hold_seconds,
            drag_move_threshold_px=config.drag_move_threshold_px,
            double_click_window_seconds=config.double_click_window_seconds,
        )
        self.file_manager = file_manager or FileManager(
            mouse=self.mouse,
            confirm_delete=config.confirm_delete,
        )
        self.volume = volume or VolumeController(mouse=self.mouse, dry_run=config.dry_run)
        self.brightness = brightness or BrightnessController(dry_run=config.dry_run)
        self.launcher = launcher or AppLauncher(
            mouse=self.mouse,
            apps_map=config.apps,
            dry_run=config.dry_run,
        )
        self.screenshot = screenshot or ScreenshotManager(
            output_dir=config.screenshots_dir,
            dry_run=config.dry_run,
        )

        self.on_toggle_keyboard = on_toggle_keyboard
        self.on_keyboard_hover = on_keyboard_hover
        self.on_keyboard_press = on_keyboard_press
        self.on_merge_folders = on_merge_folders
        self.on_event = on_event

        self.mode: InteractionMode = InteractionMode.MOUSE
        self.keyboard_visible: bool = False

        # Temporal buffers
        self._palm_history: Deque[Tuple[float, float, float]] = deque(maxlen=12)
        self._two_hand_history: Deque[Tuple[float, float]] = deque(maxlen=30)
        self._merge_miss_frames: int = 0
        self._merge_close_since: Optional[float] = None
        self._prev_scroll_y: Optional[float] = None
        self._hold_key: Optional[str] = None
        self._hold_start: float = 0.0
        self._cooldowns: Dict[str, float] = {}
        self._keyboard_pinch_active: bool = False
        self._dwell_anchor: Optional[Tuple[int, int]] = None
        self._dwell_start: float = 0.0
        self._dwell_cooldown_until: float = 0.0
        self.custom_classifier = custom_classifier
        self.on_custom_action = on_custom_action
        self.on_mission_steer = on_mission_steer
        self.on_mission_zoom = on_mission_zoom
        self.on_mission_reset = on_mission_reset
        self.biometric_auth = biometric_auth
        self.interlock = interlock
        self.on_mission_command = on_mission_command
        self.blackbox = blackbox
        self._prev_zoom_dist: Optional[float] = None
        self._prev_zoom_ts: float = 0.0

    def set_mode(self, mode: InteractionMode) -> None:
        if self.mode != mode:
            self.drag_drop.cancel()
            self._reset_hold()
            self._palm_history.clear()
            self._two_hand_history.clear()
            self._prev_scroll_y = None
            self.mode = mode
            self._emit(f"Mode switched to {mode.value}")

    def _emit(self, msg: str) -> None:
        if self.on_event is not None:
            self.on_event(msg)

    def _effective_pinch_thresholds(self) -> Tuple[float, float, float]:
        if getattr(self.config, "glove_mode", False):
            p_start = float(getattr(self.config, "glove_pinch_ratio", 0.44))
            p_rel = p_start + 0.10
            p_freeze = max(p_rel + 0.06, float(getattr(self.config, "pinch_freeze_ratio", 0.52)))
            return p_start, p_rel, p_freeze
        return (
            self.config.pinch_start_ratio,
            self.config.pinch_release_ratio,
            getattr(self.config, "pinch_freeze_ratio", 0.52),
        )

    def _check_biometric(self, hand: HandData, mode: InteractionMode) -> Optional[GestureResult]:
        if (
            getattr(self.config, "biometric_lock_enabled", False)
            and self.biometric_auth is not None
            and getattr(self.biometric_auth, "is_enrolled", False)
        ):
            ok, dist = self.biometric_auth.verify(hand)  # type: ignore[attr-defined]
            if not ok:
                msg = f"Biometric Deny (dist={dist:.2f})"
                if self.blackbox is not None:
                    self.blackbox.record(  # type: ignore[attr-defined]
                        "SECURITY",
                        mode=mode.value,
                        gesture="BIO_AUTH_DENIED",
                        detail=msg,
                    )
                return GestureResult(
                    mode=mode,
                    gesture_name="BIO_AUTH_DENIED",
                    action_triggered=msg,
                )
        return None

    def _reset_hold(self) -> None:
        self._hold_key = None
        self._hold_start = 0.0

    def _in_cooldown(self, key: str, duration: float, now: float) -> bool:
        if key not in self._cooldowns:
            return False
        return (now - self._cooldowns[key]) < duration

    def _mark_cooldown(self, key: str, now: float) -> None:
        self._cooldowns[key] = now

    def _check_hold(self, key: str, required_seconds: float, cooldown: float, now: float) -> Tuple[bool, float]:
        """Track how long `key` has been continuously held; returns (triggered, progress)."""
        if self._in_cooldown(key, cooldown, now):
            return False, 0.0
        if self._hold_key != key:
            self._hold_key = key
            self._hold_start = now
            return False, 0.0
        elapsed = now - self._hold_start
        progress = min(elapsed / max(required_seconds, 1e-3), 1.0)
        if elapsed >= required_seconds:
            self._mark_cooldown(key, now)
            self._reset_hold()
            return True, 1.0
        return False, progress

    def _detect_swipe(self, now: float) -> Optional[str]:
        """Detect fast horizontal or vertical palm swipes from recent history."""
        if len(self._palm_history) < 5 or self._in_cooldown("swipe", self.config.swipe_cooldown_seconds, now):
            return None

        # Compare oldest point within last 0.28s to newest point
        t_new, x_new, y_new = self._palm_history[-1]
        ref = None
        for t_old, x_old, y_old in self._palm_history:
            if (t_new - t_old) <= 0.28:
                ref = (t_old, x_old, y_old)
                break
        if ref is None:
            return None

        _, x_old, y_old = ref
        dx = x_new - x_old
        dy = y_new - y_old

        if abs(dx) >= self.config.swipe_min_dx and abs(dy) <= self.config.swipe_max_off_axis:
            self._mark_cooldown("swipe", now)
            self._palm_history.clear()
            return "SWIPE_RIGHT" if dx > 0 else "SWIPE_LEFT"

        if dy >= self.config.swipe_min_dy and abs(dx) <= self.config.swipe_max_off_axis:
            self._mark_cooldown("swipe", now)
            self._palm_history.clear()
            return "SWIPE_DOWN"

        return None

    def _fire_merge(self, mode: InteractionMode, ts: float) -> GestureResult:
        """Execute folder merge callback or FileManager merge and return MERGE_FOLDERS result."""
        self._mark_cooldown("merge_folders", ts)
        self._two_hand_history.clear()
        self._merge_close_since = None
        self._merge_miss_frames = 0
        self._palm_history.clear()
        self.drag_drop.cancel()
        self._emit("Two-Hand Merge Triggered!")
        if self.on_merge_folders is not None:
            msg = self.on_merge_folders()
        else:
            msg = self.file_manager.merge_selected_or_picked(move_items=self.config.merge_move_files)
        self._emit(msg)
        return GestureResult(
            mode=mode,
            gesture_name="MERGE_FOLDERS",
            action_triggered=msg,
            hold_progress=1.0,
        )

    def _detect_two_hand_merge(
        self, hands: List[HandData], mode: InteractionMode, ts: float
    ) -> Optional[GestureResult]:
        """Detect bringing two open palms together (clap, hold close, or clap-occlusion) to merge folders."""
        if not self.config.enable_merge_gesture:
            self._two_hand_history.clear()
            self._merge_close_since = None
            return None

        if self._in_cooldown("merge_folders", self.config.merge_cooldown_seconds, ts):
            self._two_hand_history.clear()
            self._merge_close_since = None
            return None

        was_separated = any(
            d >= self.config.merge_start_distance
            for t_old, d in self._two_hand_history
            if (ts - t_old) <= self.config.merge_window_seconds
        )
        last_close = (
            self._two_hand_history
            and (ts - self._two_hand_history[-1][0]) <= 0.35
            and self._two_hand_history[-1][1] <= 0.27
        )

        # If both palms just touched/occluded into 1 hand right after approaching from apart -> trigger!
        if len(hands) < 2:
            if was_separated and last_close and hands[0].total_fingers_up >= 3:
                return self._fire_merge(mode, ts)
            self._merge_miss_frames += 1
            if self._merge_miss_frames > 4:
                self._two_hand_history.clear()
                self._merge_close_since = None
            return None

        h1, h2 = hands[0], hands[1]
        min_fingers = 3 if (was_separated or self._merge_close_since is not None) else 4
        if h1.total_fingers_up < min_fingers or h2.total_fingers_up < min_fingers:
            self._merge_miss_frames += 1
            if self._merge_miss_frames > 4:
                self._two_hand_history.clear()
                self._merge_close_since = None
            return None

        self._merge_miss_frames = 0
        dist = math.hypot(
            h1.palm_center[0] - h2.palm_center[0],
            h1.palm_center[1] - h2.palm_center[1],
        )
        self._two_hand_history.append((ts, dist))

        avg_scale = (h1.hand_scale + h2.hand_scale) / 2.0
        trigger_dist = max(self.config.merge_trigger_distance, avg_scale * 1.25)

        if dist <= 0.28:
            if self._merge_close_since is None:
                self._merge_close_since = ts
        else:
            self._merge_close_since = None

        held_close = self._merge_close_since is not None and (ts - self._merge_close_since) >= 0.45

        if (was_separated and dist <= trigger_dist) or held_close:
            return self._fire_merge(mode, ts)

        if dist < self.config.merge_start_distance:
            span = max(self.config.merge_start_distance - trigger_dist, 1e-4)
            prog = max(0.0, min((self.config.merge_start_distance - dist) / span, 0.99))
            return GestureResult(mode=mode, gesture_name="MERGE_APPROACH", hold_progress=prog)

        return None

    def _detect_two_hand_zoom(
        self, hands: List[HandData], mode: InteractionMode, ts: float
    ) -> Optional[GestureResult]:
        """Detect two-hand pinch spread/pinch to zoom (3D Twin in MISSION mode, Ctrl+Wheel otherwise)."""
        if len(hands) < 2:
            self._prev_zoom_dist = None
            return None

        h1, h2 = hands[0], hands[1]
        both_pinch = (
            h1.thumb_index_ratio <= 0.38
            and h2.thumb_index_ratio <= 0.38
            and h1.fingers_up[2] == 0 and h1.fingers_up[3] == 0 and h1.fingers_up[4] == 0
            and h2.fingers_up[2] == 0 and h2.fingers_up[3] == 0 and h2.fingers_up[4] == 0
        )
        if not both_pinch:
            self._prev_zoom_dist = None
            return None

        dx = h1.palm_center[0] - h2.palm_center[0]
        dy = h1.palm_center[1] - h2.palm_center[1]
        dist = (dx * dx + dy * dy) ** 0.5

        if self._prev_zoom_dist is None or (ts - self._prev_zoom_ts) > 0.45:
            self._prev_zoom_dist = dist
            self._prev_zoom_ts = ts
            return GestureResult(mode=mode, gesture_name="PINCH_ZOOM_READY")

        dz = dist - self._prev_zoom_dist
        self._prev_zoom_ts = ts
        if abs(dz) < 0.025:
            return GestureResult(mode=mode, gesture_name="PINCH_ZOOM")

        self._prev_zoom_dist = dist
        if mode == InteractionMode.MISSION:
            if self.on_mission_zoom is not None:
                self.on_mission_zoom(dz * 2.5)
            msg = f"Mission Zoom {'In' if dz > 0 else 'Out'}"
            return GestureResult(mode=mode, gesture_name="PINCH_ZOOM", action_triggered=msg)

        steps = max(-5, min(5, int(round(dz * 35.0))))
        if steps == 0:
            steps = 1 if dz > 0 else -1
        self.mouse.zoom(steps)
        msg = f"Zoom {'In' if steps > 0 else 'Out'} ({steps:+d})"
        self._emit(msg)
        return GestureResult(mode=mode, gesture_name="PINCH_ZOOM", action_triggered=msg)

    def _resolve_two_hand_mode(self, hands: List[HandData]) -> InteractionMode:
        """If two hands are visible, allow Left hand to temporarily pick control mode."""
        if len(hands) < 2:
            return self.mode
        # Keep active mode locked when both hands are performing Pinch-to-Zoom
        if (
            hands[0].thumb_index_ratio <= 0.38
            and hands[1].thumb_index_ratio <= 0.38
            and hands[0].fingers_up[2:] == (0, 0, 0)
            and hands[1].fingers_up[2:] == (0, 0, 0)
        ):
            return self.mode
        left_hand = next((h for h in hands if h.handedness == "Left"), None)
        if left_hand is None:
            return self.mode
        f = left_hand.fingers_up
        if f == (1, 1, 0, 0, 0):
            return InteractionMode.VOLUME
        if f == (0, 1, 1, 1, 0):
            return InteractionMode.BRIGHTNESS
        if f == (0, 1, 1, 0, 0):
            return InteractionMode.MEDIA
        if f == (0, 1, 0, 0, 1):
            return InteractionMode.APPS
        return self.mode

    def process_hands(self, hands: List[HandData], now: Optional[float] = None) -> GestureResult:
        """Process detected hands for the current frame and dispatch desktop actions."""
        ts = time.monotonic() if now is None else now
        if not hands:
            self.drag_drop.cancel()
            self._palm_history.clear()
            self._two_hand_history.clear()
            self._prev_scroll_y = None
            self._reset_hold()
            return GestureResult(mode=self.mode, gesture_name="NO_HAND")

        active_mode = self._resolve_two_hand_mode(hands)
        merge_res = self._detect_two_hand_merge(hands, active_mode, ts)
        if merge_res is not None:
            self._prev_zoom_dist = None
            return merge_res

        zoom_res = self._detect_two_hand_zoom(hands, active_mode, ts)
        if zoom_res is not None:
            return zoom_res

        primary = next((h for h in hands if h.handedness == "Right"), hands[0])
        bio_block = self._check_biometric(primary, active_mode)
        if bio_block is not None:
            return bio_block

        self._palm_history.append((ts, primary.palm_center[0], primary.palm_center[1]))

        if active_mode == InteractionMode.VOLUME:
            res = self._handle_volume_mode(primary, active_mode)
        elif active_mode == InteractionMode.BRIGHTNESS:
            res = self._handle_brightness_mode(primary, active_mode)
        elif active_mode == InteractionMode.MEDIA:
            res = self._handle_media_mode(primary, active_mode, ts)
        elif active_mode == InteractionMode.APPS:
            res = self._handle_apps_mode(primary, active_mode, ts)
        elif active_mode == InteractionMode.MISSION:
            res = self._handle_mission_mode(primary, active_mode, ts)
        elif active_mode == InteractionMode.KEYBOARD or self.keyboard_visible:
            res = self._handle_keyboard_mode(primary, active_mode, ts)
        else:
            res = self._handle_mouse_mode(primary, active_mode, ts)

        if self.blackbox is not None and res.action_triggered:
            self.blackbox.record(  # type: ignore[attr-defined]
                "GESTURE",
                mode=res.mode.value,
                gesture=res.gesture_name,
                detail=res.action_triggered,
            )
        return res

    def _handle_volume_mode(self, hand: HandData, mode: InteractionMode) -> GestureResult:
        vol = self.volume.set_from_pinch_ratio(hand.thumb_index_ratio)
        msg = f"Volume: {vol}%" if vol is not None else None
        if msg:
            self._emit(msg)
        return GestureResult(mode=mode, gesture_name="VOLUME_CONTROL", action_triggered=msg)

    def _handle_brightness_mode(self, hand: HandData, mode: InteractionMode) -> GestureResult:
        level = self.brightness.set_from_hand_height(hand.palm_center[1])
        msg = f"Brightness: {level}%" if level is not None else None
        if msg:
            self._emit(msg)
        return GestureResult(mode=mode, gesture_name="BRIGHTNESS_CONTROL", action_triggered=msg)

    def _handle_media_mode(self, hand: HandData, mode: InteractionMode, ts: float) -> GestureResult:
        swipe = self._detect_swipe(ts)
        if swipe == "SWIPE_RIGHT":
            msg = self.launcher.next_track()
            self._emit(msg)
            return GestureResult(mode=mode, gesture_name="MEDIA_NEXT", action_triggered=msg)
        if swipe == "SWIPE_LEFT":
            msg = self.launcher.previous_track()
            self._emit(msg)
            return GestureResult(mode=mode, gesture_name="MEDIA_PREV", action_triggered=msg)

        if hand.fingers_up == (1, 1, 1, 1, 1):
            fired, prog = self._check_hold("media_play_pause", 0.55, self.config.gesture_cooldown_seconds, ts)
            if fired:
                msg = self.launcher.play_pause()
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="MEDIA_PLAY_PAUSE", action_triggered=msg, hold_progress=1.0)
            return GestureResult(mode=mode, gesture_name="HOLD_PLAY_PAUSE", hold_progress=prog)

        if hand.fingers_up == (1, 1, 0, 0, 0):
            vol = self.volume.set_from_pinch_ratio(hand.thumb_index_ratio)
            msg = f"Volume: {vol}%" if vol is not None else None
            return GestureResult(mode=mode, gesture_name="MEDIA_VOLUME", action_triggered=msg)

        self._reset_hold()
        return GestureResult(mode=mode, gesture_name="MEDIA_READY")

    def _handle_apps_mode(self, hand: HandData, mode: InteractionMode, ts: float) -> GestureResult:
        finger_to_app = {
            (0, 1, 0, 0, 0): "chrome",
            (0, 1, 1, 0, 0): "vscode",
            (0, 1, 1, 1, 0): "explorer",
            (0, 1, 1, 1, 1): "calculator",
            (1, 1, 1, 1, 1): "notepad",
        }
        app_name = finger_to_app.get(hand.fingers_up)
        if app_name is not None:
            fired, prog = self._check_hold(f"app_{app_name}", 0.85, 1.8, ts)
            if fired:
                msg = self.launcher.open_app(app_name)
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name=f"LAUNCH_{app_name.upper()}", action_triggered=msg, hold_progress=1.0)
            return GestureResult(mode=mode, gesture_name=f"HOLD_OPEN_{app_name.upper()}", hold_progress=prog)

        self._reset_hold()
        return GestureResult(mode=mode, gesture_name="APPS_SELECT_1_TO_5")

    def _handle_keyboard_mode(self, hand: HandData, mode: InteractionMode, ts: float) -> GestureResult:
        # Rock sign toggles virtual keyboard off
        if hand.fingers_up == (0, 1, 0, 0, 1):
            fired, prog = self._check_hold("toggle_kb", 0.75, 1.4, ts)
            if fired and self.on_toggle_keyboard is not None:
                visible = self.on_toggle_keyboard()
                self.keyboard_visible = visible
                if not visible and self.mode == InteractionMode.KEYBOARD:
                    self.mode = InteractionMode.MOUSE
                msg = "Virtual Keyboard Shown" if visible else "Virtual Keyboard Hidden"
                self._emit(msg)
                return GestureResult(mode=self.mode, gesture_name="TOGGLE_KEYBOARD", action_triggered=msg)
            return GestureResult(mode=mode, gesture_name="HOLD_CLOSE_KB", hold_progress=prog)

        p_start, p_rel, pinch_freeze = self._effective_pinch_thresholds()
        ix, iy = hand.index_tip
        if self.mouse._initialized and (self._keyboard_pinch_active or hand.thumb_index_ratio <= pinch_freeze):
            cx, cy = self.mouse.current_pos
        else:
            cx, cy = self.mouse.move_to_normalized(ix, iy)
        if self.on_keyboard_hover is not None:
            self.on_keyboard_hover(cx, cy)

        if not self._keyboard_pinch_active and hand.thumb_index_ratio <= p_start:
            self._keyboard_pinch_active = True
            key = self.on_keyboard_press(cx, cy) if self.on_keyboard_press else None
            if key:
                msg = f"Typed: {key}"
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="KEYBOARD_TYPE", action_triggered=msg, cursor_pos=(cx, cy))
        elif self._keyboard_pinch_active and hand.thumb_index_ratio >= p_rel:
            self._keyboard_pinch_active = False

        return GestureResult(mode=mode, gesture_name="KEYBOARD_CURSOR", cursor_pos=(cx, cy))

    def _handle_mouse_mode(self, hand: HandData, mode: InteractionMode, ts: float) -> GestureResult:
        f = hand.fingers_up
        p_start, p_rel, pinch_freeze = self._effective_pinch_thresholds()
        self.drag_drop.pinch_start_ratio = p_start
        self.drag_drop.pinch_release_ratio = p_rel

        # 1. Cursor Movement & Click / Double Click / Drag & Drop:
        # Active when Index is up, or while pinched/pending/dragging with middle/ring/pinky down.
        pinch_or_active = (
            self.drag_drop.state != DragState.IDLE
            or hand.thumb_index_ratio <= p_start
        )
        if (f[2] == 0 and f[3] == 0 and f[4] == 0 and (f[1] == 1 or pinch_or_active)) or self.drag_drop.is_dragging:
            self._prev_scroll_y = None
            self._reset_hold()
            ix, iy = hand.index_tip
            # Freeze cursor while thumb+index are pinching so bending the index down never misses the target!
            should_freeze = (
                self.mouse._initialized
                and self.drag_drop.state != DragState.DRAGGING
                and (
                    self.drag_drop.state == DragState.PINCH_PENDING
                    or hand.thumb_index_ratio <= pinch_freeze
                )
            )
            if should_freeze:
                cx, cy = self.mouse.current_pos
            else:
                cx, cy = self.mouse.move_to_normalized(ix, iy)

            event = self.drag_drop.update(hand.thumb_index_ratio, (cx, cy), now=ts)

            action_msg: Optional[str] = None
            g_name = "CURSOR"
            dwell_progress = 0.0
            if event == "left_click":
                action_msg = "Left Click"
                g_name = "LEFT_CLICK"
                self._dwell_anchor = None
            elif event == "double_click":
                action_msg = "Double Click"
                g_name = "DOUBLE_CLICK"
                self._dwell_anchor = None
            elif event == "drag_start":
                action_msg = "Drag Started"
                g_name = "DRAGGING"
                self._dwell_anchor = None
            elif event == "dragging":
                g_name = "DRAGGING"
                self._dwell_anchor = None
            elif event == "drop":
                action_msg = "Dropped Item"
                g_name = "DROP"
                self._dwell_anchor = None
            elif (
                getattr(self.config, "enable_dwell_click", False)
                and self.drag_drop.state == DragState.IDLE
                and hand.thumb_index_ratio > pinch_freeze
                and ts >= self._dwell_cooldown_until
            ):
                dwell_r = getattr(self.config, "dwell_radius_px", 18.0)
                dwell_sec = max(getattr(self.config, "dwell_click_seconds", 0.95), 0.2)
                if self._dwell_anchor is None or math.hypot(cx - self._dwell_anchor[0], cy - self._dwell_anchor[1]) > dwell_r:
                    self._dwell_anchor = (cx, cy)
                    self._dwell_start = ts
                else:
                    elapsed = ts - self._dwell_start
                    if elapsed >= dwell_sec:
                        self.mouse.left_click()
                        self._dwell_anchor = None
                        self._dwell_cooldown_until = ts + 1.05
                        action_msg = "Dwell Click"
                        g_name = "LEFT_CLICK"
                        dwell_progress = 1.0
                    elif elapsed >= 0.15:
                        dwell_progress = min(elapsed / dwell_sec, 0.99)
            else:
                self._dwell_anchor = None

            if action_msg:
                self._emit(action_msg)
            return GestureResult(
                mode=mode,
                gesture_name=g_name,
                action_triggered=action_msg,
                hold_progress=dwell_progress,
                dragging=self.drag_drop.is_dragging,
                cursor_pos=(cx, cy),
            )

        self._dwell_anchor = None
        self.drag_drop.cancel()

        # 2. Two Fingers Up (Index + Middle): Undo/Redo Swipe, Scroll, Right Click, or Screenshot (Victory)
        if f == (0, 1, 1, 0, 0):
            swipe = self._detect_swipe(ts)
            if swipe == "SWIPE_LEFT":
                self._reset_hold()
                self._prev_scroll_y = None
                msg = self.file_manager.undo()
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="UNDO_SWIPE", action_triggered=msg)
            if swipe == "SWIPE_RIGHT":
                self._reset_hold()
                self._prev_scroll_y = None
                msg = self.file_manager.redo()
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="REDO_SWIPE", action_triggered=msg)

            mid_y = (hand.index_tip[1] + hand.middle_tip[1]) / 2.0
            if self._prev_scroll_y is not None:
                dy = mid_y - self._prev_scroll_y
                if abs(dy) > 0.014:
                    self._reset_hold()
                    # Hand moves up (dy < 0) -> scroll up (positive wheel)
                    delta = int(-dy * 15 * self.config.scroll_sensitivity)
                    self.mouse.scroll(delta)
                    self._prev_scroll_y = mid_y
                    direction = "SCROLL_UP" if delta > 0 else "SCROLL_DOWN"
                    return GestureResult(mode=mode, gesture_name=direction)
            self._prev_scroll_y = mid_y

            # Index + Middle closed together -> Right Click
            if hand.index_middle_ratio < 0.28:
                fired, prog = self._check_hold("right_click", 0.30, self.config.gesture_cooldown_seconds, ts)
                if fired:
                    self.mouse.right_click()
                    msg = "Right Click"
                    self._emit(msg)
                    return GestureResult(mode=mode, gesture_name="RIGHT_CLICK", action_triggered=msg, hold_progress=1.0)
                return GestureResult(mode=mode, gesture_name="HOLD_RIGHT_CLICK", hold_progress=prog)

            # Index + Middle spread (Victory sign) held -> Screenshot
            if hand.index_middle_ratio >= 0.35:
                fired, prog = self._check_hold("screenshot", self.config.screenshot_hold_seconds, 1.8, ts)
                if fired:
                    path = self.screenshot.capture()
                    msg = f"Screenshot saved: {path}"
                    self._emit(msg)
                    return GestureResult(mode=mode, gesture_name="SCREENSHOT", action_triggered=msg, hold_progress=1.0)
                return GestureResult(mode=mode, gesture_name="HOLD_SCREENSHOT", hold_progress=prog)

            return GestureResult(mode=mode, gesture_name="TWO_FINGERS")

        self._prev_scroll_y = None

        # 3. Three Fingers Up -> Copy (Ctrl+C)
        if f == (0, 1, 1, 1, 0):
            fired, prog = self._check_hold("copy", self.config.action_hold_seconds, self.config.gesture_cooldown_seconds, ts)
            if fired:
                msg = self.file_manager.copy()
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="COPY", action_triggered=msg, hold_progress=1.0)
            return GestureResult(mode=mode, gesture_name="HOLD_COPY", hold_progress=prog)

        # 4. Four Fingers Up -> Paste (Ctrl+V)
        if f == (0, 1, 1, 1, 1):
            fired, prog = self._check_hold("paste", self.config.action_hold_seconds, self.config.gesture_cooldown_seconds, ts)
            if fired:
                msg = self.file_manager.paste()
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="PASTE", action_triggered=msg, hold_progress=1.0)
            return GestureResult(mode=mode, gesture_name="HOLD_PASTE", hold_progress=prog)

        # 5. Open Palm / Five Fingers: Swipe Left = Alt+Tab, Swipe Down = Minimize All, Hold = Minimize All
        if f == (1, 1, 1, 1, 1):
            swipe = self._detect_swipe(ts)
            if swipe == "SWIPE_LEFT":
                self._reset_hold()
                msg = self.launcher.task_switch()
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="TASK_SWITCH", action_triggered=msg)
            if swipe == "SWIPE_DOWN":
                self._reset_hold()
                msg = self.launcher.minimize_all_windows()
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="MINIMIZE_ALL", action_triggered=msg)

            fired, prog = self._check_hold("minimize_all", 1.0, self.config.gesture_cooldown_seconds, ts)
            if fired:
                msg = self.launcher.minimize_all_windows()
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="MINIMIZE_ALL", action_triggered=msg, hold_progress=1.0)
            return GestureResult(mode=mode, gesture_name="OPEN_PALM", hold_progress=prog)

        # 6. Thumb + Pinky (Shaka or Thumb-Pinky pinch) -> Delete Selected File
        if f == (1, 0, 0, 0, 1) or (hand.thumb_pinky_ratio <= self.config.pinky_pinch_ratio and f[1] == 0 and f[2] == 0):
            fired, prog = self._check_hold("delete_file", 0.80, 1.5, ts)
            if fired:
                if getattr(self.config, "two_key_interlock_enabled", False) and self.interlock is not None:
                    ok, gate_msg = self.interlock.consume_if_armed("delete file", now=ts)  # type: ignore[attr-defined]
                    if not ok:
                        self._emit(gate_msg)
                        return GestureResult(mode=mode, gesture_name="INTERLOCK_BLOCKED", action_triggered=gate_msg, hold_progress=1.0)
                msg = self.file_manager.delete_selected()
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="DELETE_FILE", action_triggered=msg, hold_progress=1.0)
            return GestureResult(mode=mode, gesture_name="HOLD_DELETE", hold_progress=prog)

        # 7. Rock Sign (Index + Pinky) -> Toggle Virtual Keyboard
        if f == (0, 1, 0, 0, 1):
            fired, prog = self._check_hold("toggle_kb", 0.75, 1.4, ts)
            if fired and self.on_toggle_keyboard is not None:
                visible = self.on_toggle_keyboard()
                self.keyboard_visible = visible
                msg = "Virtual Keyboard Shown" if visible else "Virtual Keyboard Hidden"
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="TOGGLE_KEYBOARD", action_triggered=msg, hold_progress=1.0)
            return GestureResult(mode=mode, gesture_name="HOLD_KEYBOARD", hold_progress=prog)

        # 7b. Mouse-Lift Clutch (Pinky Only) -> Pause cursor safely so user can reposition hand
        if f == (0, 0, 0, 0, 1):
            self._reset_hold()
            return GestureResult(mode=mode, gesture_name="CLUTCH_PAUSE", cursor_pos=self.mouse.current_pos)

        # 7c. Tactical Arm Salute (Thumb + Index + Pinky) -> Arm Two-Key Safety Interlock
        if f == (1, 1, 0, 0, 1):
            fired, prog = self._check_hold("arm_two_key", 0.45, 2.0, ts)
            if fired:
                if self.interlock is not None:
                    win_sec = self.interlock.arm(source="GESTURE", now=ts)  # type: ignore[attr-defined]
                    msg = f"TWO-KEY ARMED ({win_sec:.0f}s)"
                else:
                    msg = "TWO-KEY ARMED"
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="TWO_KEY_ARMED", action_triggered=msg, hold_progress=1.0)
            return GestureResult(mode=mode, gesture_name="HOLD_TWO_KEY_ARM", hold_progress=prog)

        # 8. Closed Fist -> Lock Screen (with 2.0s hold safety)
        if f == (0, 0, 0, 0, 0) and self.config.enable_lock_gesture:
            fired, prog = self._check_hold("lock_screen", self.config.lock_hold_seconds, 3.0, ts)
            if fired:
                if getattr(self.config, "two_key_interlock_enabled", False) and self.interlock is not None:
                    ok, gate_msg = self.interlock.consume_if_armed("lock screen", now=ts)  # type: ignore[attr-defined]
                    if not ok:
                        self._emit(gate_msg)
                        return GestureResult(mode=mode, gesture_name="INTERLOCK_BLOCKED", action_triggered=gate_msg, hold_progress=1.0)
                msg = self.launcher.lock_screen()
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="LOCK_SCREEN", action_triggered=msg, hold_progress=1.0)
            return GestureResult(mode=mode, gesture_name="HOLD_LOCK_SCREEN", hold_progress=prog)

        # 9. Personal ML-Trained Custom Gestures (open-set guarded KNN)
        if self.custom_classifier is not None:
            match = self.custom_classifier.predict(hand)
            if match is not None:
                cname, conf, act_type, act_arg = match
                fired, prog = self._check_hold(f"custom_{cname}", 0.55, 1.4, ts)
                if fired:
                    msg = self._dispatch_custom_gesture(cname, act_type, act_arg, conf)
                    return GestureResult(
                        mode=mode,
                        gesture_name=f"CUSTOM:{cname}",
                        action_triggered=msg,
                        hold_progress=1.0,
                    )
                return GestureResult(
                    mode=mode,
                    gesture_name=f"HOLD_CUSTOM:{cname}",
                    hold_progress=prog,
                )

        self._reset_hold()
        return GestureResult(mode=mode, gesture_name="IDLE")

    def _dispatch_custom_gesture(
        self, cname: str, act_type: str, act_arg: str, conf: float
    ) -> str:
        """Execute the configured action for a matched custom ML gesture."""
        if self.on_custom_action is not None:
            msg = self.on_custom_action(act_type, act_arg)
            if msg:
                self._emit(msg)
                return msg
        kind = act_type.strip().lower()
        if kind == "app" and act_arg:
            msg = self.launcher.open_app(act_arg)
        elif kind == "hotkey" and act_arg:
            keys = [k.strip() for k in act_arg.replace("+", ",").split(",") if k.strip()]
            if keys:
                self.mouse.send_hotkey(*keys)
            msg = f"Custom Hotkey {act_arg}"
        elif kind == "mode" and act_arg:
            try:
                self.set_mode(InteractionMode(act_arg.strip().upper()))
                msg = f"Mode -> {act_arg.strip().upper()}"
            except ValueError:
                msg = f"Unknown mode: {act_arg}"
        else:
            msg = f"Custom {cname} ({conf:.0%}): {act_arg or kind}"
        self._emit(msg)
        return msg

    def _handle_mission_mode(
        self, hand: HandData, mode: InteractionMode, ts: float
    ) -> GestureResult:
        """Steer, clutch-freeze, uplink WAYPOINT_HOLD/RTL, or reset the 3D Digital Twin."""
        f = hand.fingers_up
        if f == (1, 1, 1, 1, 1):
            fired, prog = self._check_hold("mission_reset", 0.5, 1.5, ts)
            if fired:
                if self.on_mission_reset is not None:
                    self.on_mission_reset()
                msg = "Mission Attitude Reset"
                self._emit(msg)
                return GestureResult(
                    mode=mode,
                    gesture_name="MISSION_RESET",
                    action_triggered=msg,
                    hold_progress=1.0,
                )
            return GestureResult(mode=mode, gesture_name="HOLD_MISSION_RESET", hold_progress=prog)

        if f == (0, 1, 1, 0, 0):
            fired, prog = self._check_hold("mission_hold", 0.6, 2.0, ts)
            if fired:
                if self.on_mission_command is not None:
                    self.on_mission_command("WAYPOINT_HOLD")
                msg = "Mission Uplink -> WAYPOINT_HOLD"
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="MISSION_HOLD", action_triggered=msg, hold_progress=1.0)
            return GestureResult(mode=mode, gesture_name="HOLD_MISSION_WAYPOINT", hold_progress=prog)

        if f == (1, 0, 0, 0, 1):
            fired, prog = self._check_hold("mission_rtl", 0.7, 2.5, ts)
            if fired:
                if getattr(self.config, "two_key_interlock_enabled", False) and self.interlock is not None:
                    ok, gate_msg = self.interlock.consume_if_armed("mission RTL", now=ts)  # type: ignore[attr-defined]
                    if not ok:
                        self._emit(gate_msg)
                        return GestureResult(mode=mode, gesture_name="INTERLOCK_BLOCKED", action_triggered=gate_msg, hold_progress=1.0)
                if self.on_mission_command is not None:
                    self.on_mission_command("RTL")
                msg = "Mission Uplink -> RTL"
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="MISSION_RTL", action_triggered=msg, hold_progress=1.0)
            return GestureResult(mode=mode, gesture_name="HOLD_MISSION_RTL", hold_progress=prog)

        if f == (1, 1, 0, 0, 1):
            fired, prog = self._check_hold("arm_two_key", 0.45, 2.0, ts)
            if fired:
                if self.interlock is not None:
                    win_sec = self.interlock.arm(source="GESTURE", now=ts)  # type: ignore[attr-defined]
                    msg = f"TWO-KEY ARMED ({win_sec:.0f}s)"
                else:
                    msg = "TWO-KEY ARMED"
                self._emit(msg)
                return GestureResult(mode=mode, gesture_name="TWO_KEY_ARMED", action_triggered=msg, hold_progress=1.0)
            return GestureResult(mode=mode, gesture_name="HOLD_TWO_KEY_ARM", hold_progress=prog)

        self._reset_hold()
        if f == (0, 0, 0, 0, 1):
            return GestureResult(mode=mode, gesture_name="CLUTCH_PAUSE")

        if self.on_mission_steer is not None:
            self.on_mission_steer(hand.palm_center[0], hand.palm_center[1])
        return GestureResult(mode=mode, gesture_name="MISSION_STEER")
