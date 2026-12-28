"""Comprehensive unit and integration tests for GestureJARVIS."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import List, Tuple

import numpy as np

from ai import AIAssistant, extract_pdf_text
from config import AppConfig
from drag_drop import DragDropController, DragState
from gestures import GestureEngine, InteractionMode
from hand_tracking import (
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_IP,
    THUMB_MCP,
    THUMB_TIP,
    WRIST,
    HandData,
    HandTracker,
    compute_hand_data,
)
from mouse_control import MouseController
from voice import VoiceAssistant


def make_hand(
    fingers: Tuple[int, int, int, int, int] = (0, 1, 0, 0, 0),
    handedness: str = "Right",
    palm_xy: Tuple[float, float] = (0.5, 0.5),
    thumb_index_ratio: float = 0.75,
    thumb_pinky_ratio: float = 0.95,
    index_middle_ratio: float = 0.45,
) -> HandData:
    """Create a synthetic HandData instance for deterministic gesture testing."""
    cx, cy = palm_xy
    lms: List[Tuple[float, float, float]] = [(cx, cy, 0.0) for _ in range(21)]
    lms[WRIST] = (cx, cy + 0.16, 0.0)
    lms[MIDDLE_MCP] = (cx, cy, 0.0)
    lms[INDEX_MCP] = (cx - 0.05, cy, 0.0)
    lms[RING_MCP] = (cx + 0.04, cy, 0.0)
    lms[PINKY_MCP] = (cx + 0.08, cy + 0.02, 0.0)

    # Set finger tips based on fingers tuple
    lms[INDEX_PIP] = (cx - 0.05, cy - 0.08, 0.0)
    lms[INDEX_TIP] = (cx - 0.05, cy - (0.20 if fingers[1] else 0.02), 0.0)

    lms[MIDDLE_PIP] = (cx, cy - 0.09, 0.0)
    lms[MIDDLE_TIP] = (cx, cy - (0.22 if fingers[2] else 0.02), 0.0)

    lms[RING_PIP] = (cx + 0.04, cy - 0.08, 0.0)
    lms[RING_TIP] = (cx + 0.04, cy - (0.20 if fingers[3] else 0.02), 0.0)

    lms[PINKY_PIP] = (cx + 0.08, cy - 0.06, 0.0)
    lms[PINKY_TIP] = (cx + 0.08, cy - (0.17 if fingers[4] else 0.01), 0.0)

    lms[THUMB_MCP] = (cx - 0.09, cy + 0.05, 0.0)
    lms[THUMB_IP] = (cx - 0.12, cy + 0.01, 0.0)
    lms[THUMB_TIP] = (cx - (0.18 if fingers[0] else 0.06), cy - 0.01, 0.0)

    return HandData(
        landmarks=lms,
        pixel_landmarks=[(int(x * 960), int(y * 540)) for x, y, _ in lms],
        handedness=handedness,
        fingers_up=fingers,
        palm_center=palm_xy,
        hand_scale=0.16,
        thumb_index_ratio=thumb_index_ratio,
        thumb_pinky_ratio=thumb_pinky_ratio,
        index_middle_ratio=index_middle_ratio,
    )


class TestHandGeometry(unittest.TestCase):
    def test_compute_hand_data_index_only_up(self) -> None:
        lms = [(0.5, 0.6, 0.0) for _ in range(21)]
        lms[WRIST] = (0.5, 0.8, 0.0)
        lms[INDEX_MCP] = (0.45, 0.6, 0.0)
        lms[MIDDLE_MCP] = (0.50, 0.6, 0.0)
        lms[RING_MCP] = (0.55, 0.6, 0.0)
        lms[PINKY_MCP] = (0.60, 0.62, 0.0)

        lms[THUMB_IP] = (0.44, 0.64, 0.0)
        lms[THUMB_TIP] = (0.46, 0.63, 0.0)  # tucked near index MCP

        lms[INDEX_PIP] = (0.45, 0.50, 0.0)
        lms[INDEX_TIP] = (0.45, 0.35, 0.0)  # extended

        for pip, tip, x in (
            (MIDDLE_PIP, MIDDLE_TIP, 0.50),
            (RING_PIP, RING_TIP, 0.55),
            (PINKY_PIP, PINKY_TIP, 0.60),
        ):
            lms[pip] = (x, 0.56, 0.0)
            lms[tip] = (x, 0.62, 0.0)  # curled

        hd = compute_hand_data(lms, 640, 480, handedness="Right")
        self.assertEqual(hd.fingers_up, (0, 1, 0, 0, 0))
        self.assertAlmostEqual(hd.hand_scale, 0.2, places=3)

    def test_tracker_handles_blank_frame(self) -> None:
        tracker = HandTracker()
        try:
            blank = np.zeros((240, 320, 3), dtype=np.uint8)
            hands = tracker.process(blank)
            self.assertEqual(hands, [])
        finally:
            tracker.close()


class TestMouseAndDragDrop(unittest.TestCase):
    def test_click_double_click_and_drag_drop(self) -> None:
        mouse = MouseController(dry_run=True)
        dd = DragDropController(mouse=mouse, drag_hold_seconds=0.35, double_click_window_seconds=0.45)

        # Quick tap -> Left Click
        self.assertEqual(dd.update(0.20, (500, 500), now=1.0), "pinch_start")
        self.assertEqual(dd.update(0.45, (502, 501), now=1.1), "left_click")

        # Second quick tap -> Double Click
        self.assertEqual(dd.update(0.22, (502, 501), now=1.25), "pinch_start")
        self.assertEqual(dd.update(0.46, (502, 501), now=1.32), "double_click")

        # Hold + move -> Drag & Drop
        self.assertEqual(dd.update(0.20, (200, 200), now=2.0), "pinch_start")
        self.assertEqual(dd.update(0.22, (240, 240), now=2.2), "drag_start")
        self.assertEqual(dd.state, DragState.DRAGGING)
        self.assertTrue(mouse._is_mouse_down)
        self.assertEqual(dd.update(0.45, (600, 400), now=2.8), "drop")
        self.assertFalse(mouse._is_mouse_down)


class TestGestureEngine(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = AppConfig(dry_run=True)
        self.kb_state = {"visible": False, "typed": []}
        self.engine = GestureEngine(
            config=self.cfg,
            on_toggle_keyboard=lambda: self._toggle_kb(),
            on_keyboard_press=lambda x, y: self._press_kb(),
        )

    def _toggle_kb(self) -> bool:
        self.kb_state["visible"] = not self.kb_state["visible"]
        return self.kb_state["visible"]

    def _press_kb(self) -> str:
        self.kb_state["typed"].append("A")
        return "A"

    def test_copy_paste_delete_screenshot_lock(self) -> None:
        # Copy: 3 fingers held
        h3 = make_hand((0, 1, 1, 1, 0))
        self.engine.process_hands([h3], now=1.0)
        res = self.engine.process_hands([h3], now=1.8)
        self.assertEqual(res.gesture_name, "COPY")

        # Paste: 4 fingers held
        h4 = make_hand((0, 1, 1, 1, 1))
        self.engine.process_hands([h4], now=3.0)
        res = self.engine.process_hands([h4], now=3.8)
        self.assertEqual(res.gesture_name, "PASTE")

        # Delete: Thumb + Pinky held
        h_del = make_hand((1, 0, 0, 0, 1))
        self.engine.process_hands([h_del], now=5.0)
        res = self.engine.process_hands([h_del], now=6.0)
        self.assertEqual(res.gesture_name, "DELETE_FILE")

        # Screenshot: Victory V spread held
        h_v = make_hand((0, 1, 1, 0, 0), index_middle_ratio=0.50)
        self.engine.process_hands([h_v], now=7.0)
        res = self.engine.process_hands([h_v], now=8.1)
        self.assertEqual(res.gesture_name, "SCREENSHOT")

        # Lock Screen: Closed Fist held 2s
        h_fist = make_hand((0, 0, 0, 0, 0))
        self.engine.process_hands([h_fist], now=10.0)
        res = self.engine.process_hands([h_fist], now=12.2)
        self.assertEqual(res.gesture_name, "LOCK_SCREEN")

    def test_swipes_undo_redo_task_switch_minimize(self) -> None:
        # Two-finger swipe left -> Undo
        events = [
            self.engine.process_hands(
                [make_hand((0, 1, 1, 0, 0), palm_xy=(0.7 - i * 0.05, 0.5))],
                now=1.0 + i * 0.03,
            ).gesture_name
            for i in range(6)
        ]
        self.assertIn("UNDO_SWIPE", events)

        # Two-finger swipe right -> Redo
        events = [
            self.engine.process_hands(
                [make_hand((0, 1, 1, 0, 0), palm_xy=(0.3 + i * 0.05, 0.5))],
                now=3.0 + i * 0.03,
            ).gesture_name
            for i in range(6)
        ]
        self.assertIn("REDO_SWIPE", events)

        # Five-finger swipe left -> Alt+Tab
        events = [
            self.engine.process_hands(
                [make_hand((1, 1, 1, 1, 1), palm_xy=(0.7 - i * 0.05, 0.5))],
                now=5.0 + i * 0.03,
            ).gesture_name
            for i in range(6)
        ]
        self.assertIn("TASK_SWITCH", events)

        # Five-finger swipe down -> Minimize All
        events = [
            self.engine.process_hands(
                [make_hand((1, 1, 1, 1, 1), palm_xy=(0.5, 0.3 + i * 0.05))],
                now=7.0 + i * 0.03,
            ).gesture_name
            for i in range(6)
        ]
        self.assertIn("MINIMIZE_ALL", events)

    def test_volume_brightness_media_apps_and_keyboard_modes(self) -> None:
        # Two-hand Volume mode
        left_vol = make_hand((1, 1, 0, 0, 0), handedness="Left")
        right_vol = make_hand((1, 1, 0, 0, 0), handedness="Right", thumb_index_ratio=0.90)
        res = self.engine.process_hands([right_vol, left_vol], now=1.0)
        self.assertEqual(res.mode, InteractionMode.VOLUME)
        self.assertIn("Volume:", res.action_triggered or "")

        # Brightness mode
        self.engine.set_mode(InteractionMode.BRIGHTNESS)
        res = self.engine.process_hands([make_hand((1, 1, 1, 1, 1), palm_xy=(0.5, 0.25))], now=2.0)
        self.assertIn("Brightness:", res.action_triggered or "")

        # Media mode: next track swipe
        self.engine.set_mode(InteractionMode.MEDIA)
        events = [
            self.engine.process_hands(
                [make_hand((1, 1, 1, 1, 1), palm_xy=(0.3 + i * 0.05, 0.5))],
                now=3.0 + i * 0.03,
            ).gesture_name
            for i in range(6)
        ]
        self.assertIn("MEDIA_NEXT", events)

        # Apps mode: 1 finger -> Chrome
        self.engine.set_mode(InteractionMode.APPS)
        h1 = make_hand((0, 1, 0, 0, 0))
        self.engine.process_hands([h1], now=5.0)
        res = self.engine.process_hands([h1], now=6.0)
        self.assertEqual(res.gesture_name, "LAUNCH_CHROME")

        # Virtual Keyboard toggle & pinch typing
        self.engine.set_mode(InteractionMode.MOUSE)
        rock = make_hand((0, 1, 0, 0, 1))
        self.engine.process_hands([rock], now=8.0)
        res = self.engine.process_hands([rock], now=9.0)
        self.assertTrue(self.engine.keyboard_visible)
        res = self.engine.process_hands([make_hand((0, 1, 0, 0, 0), thumb_index_ratio=0.20)], now=9.2)
        self.assertEqual(res.gesture_name, "KEYBOARD_TYPE")
        self.assertEqual(self.kb_state["typed"], ["A"])


class TestAIAndVoice(unittest.TestCase):
    def test_pdf_extraction_and_offline_summary(self) -> None:
        from reportlab.pdfgen import canvas  # type: ignore

        with tempfile.TemporaryDirectory() as tmp:
            pdf_path = Path(tmp) / "sample.pdf"
            c = canvas.Canvas(str(pdf_path))
            c.drawString(72, 720, "GestureJARVIS is an AI desktop assistant for Windows.")
            c.drawString(72, 700, "It supports cursor movement, drag and drop, and voice commands.")
            c.drawString(72, 680, "Users can also summarize PDF documents quickly offline.")
            c.save()

            text = extract_pdf_text(pdf_path)
            self.assertIn("GestureJARVIS", text)

            cfg = AppConfig(dry_run=True, ai_provider="offline")
            ai = AIAssistant(cfg)
            summary = ai.summarize_pdf(pdf_path)
            self.assertIn("Offline PDF Summary", summary)
            self.assertIn("GestureJARVIS", summary)

    def test_voice_wake_word_and_routing(self) -> None:
        cfg = AppConfig(dry_run=True, tts_enabled=False, ai_provider="offline")
        engine = GestureEngine(cfg)
        ai = AIAssistant(cfg)
        voice = VoiceAssistant(cfg, engine, ai)
        try:
            # Ignored without wake word
            self.assertIsNone(voice.handle_spoken_phrase("open chrome"))

            # Triggered with wake word
            res = voice.handle_spoken_phrase("Jarvis open chrome")
            self.assertIn("chrome", (res or "").lower())

            # Follow-up within wake window works without repeating wake word
            res2 = voice.handle_spoken_phrase("set volume to 65")
            self.assertIn("65", res2 or "")
        finally:
            voice.shutdown()

    def test_config_round_trip_hides_api_keys(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "settings.json"
            cfg = AppConfig(openai_api_key="sk-secret", gemini_api_key="gm-secret", dry_run=True)
            cfg.save(p)
            raw = p.read_text(encoding="utf-8")
            self.assertNotIn("sk-secret", raw)
            self.assertNotIn("gm-secret", raw)


class TestFolderMerge(unittest.TestCase):
    def test_merge_folders_recursive_and_conflict_rename(self) -> None:
        from file_manager import FileManager

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "FolderA"
            dst = root / "FolderB"
            (src / "sub").mkdir(parents=True)
            (dst / "sub").mkdir(parents=True)

            (src / "notes.txt").write_text("from A", encoding="utf-8")
            (dst / "notes.txt").write_text("from B", encoding="utf-8")
            (src / "sub" / "extra.txt").write_text("nested", encoding="utf-8")

            report = FileManager.merge_folders(src, dst, move_items=False)
            self.assertEqual(report.files_merged, 2)
            self.assertEqual(report.conflicts_renamed, 1)
            self.assertEqual((dst / "notes.txt").read_text(encoding="utf-8"), "from B")
            self.assertEqual((dst / "notes (merged 1).txt").read_text(encoding="utf-8"), "from A")
            self.assertEqual((dst / "sub" / "extra.txt").read_text(encoding="utf-8"), "nested")

            # Guard against merging into own subfolder
            with self.assertRaises(ValueError):
                FileManager.merge_folders(src, src / "sub")

    def test_two_hand_merge_gesture_and_voice(self) -> None:
        cfg = AppConfig(dry_run=True, tts_enabled=False, ai_provider="offline")
        merged_calls: List[str] = []
        engine = GestureEngine(
            config=cfg,
            on_merge_folders=lambda: (merged_calls.append("merged") or "Merged 2 folders"),
        )

        # Two open hands separated -> approaching -> brought together
        left_far = make_hand((1, 1, 1, 1, 1), handedness="Left", palm_xy=(0.25, 0.5))
        right_far = make_hand((1, 1, 1, 1, 1), handedness="Right", palm_xy=(0.75, 0.5))
        res1 = engine.process_hands([right_far, left_far], now=1.0)
        self.assertNotEqual(res1.gesture_name, "MERGE_FOLDERS")

        left_mid = make_hand((1, 1, 1, 1, 1), handedness="Left", palm_xy=(0.38, 0.5))
        right_mid = make_hand((1, 1, 1, 1, 1), handedness="Right", palm_xy=(0.60, 0.5))
        res2 = engine.process_hands([right_mid, left_mid], now=1.15)
        self.assertEqual(res2.gesture_name, "MERGE_APPROACH")

        left_close = make_hand((1, 1, 1, 1, 1), handedness="Left", palm_xy=(0.45, 0.5))
        right_close = make_hand((1, 1, 1, 1, 1), handedness="Right", palm_xy=(0.55, 0.5))
        res3 = engine.process_hands([right_close, left_close], now=1.30)
        self.assertEqual(res3.gesture_name, "MERGE_FOLDERS")
        self.assertEqual(len(merged_calls), 1)

        # Voice command also routes to merge
        ai = AIAssistant(cfg)
        voice = VoiceAssistant(cfg, engine, ai)
        try:
            out = voice.handle_spoken_phrase("Jarvis merge folders")
            self.assertEqual(out, "Merged 2 folders")
            self.assertEqual(len(merged_calls), 2)
        finally:
            voice.shutdown()


if __name__ == "__main__":
    unittest.main()
