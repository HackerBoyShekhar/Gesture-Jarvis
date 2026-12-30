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

    def test_merge_move_to_single_folder_and_clap_occlusion(self) -> None:
        from file_manager import FileManager

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "Source"
            dst = root / "Combined"
            src.mkdir()
            dst.mkdir()
            (src / "a.txt").write_text("hello", encoding="utf-8")
            FileManager.merge_folders(src, dst, move_items=True)
            self.assertFalse(src.exists())
            self.assertEqual((dst / "a.txt").read_text(encoding="utf-8"), "hello")

        cfg = AppConfig(dry_run=True, tts_enabled=False, ai_provider="offline")
        calls: List[str] = []
        engine = GestureEngine(config=cfg, on_merge_folders=lambda: (calls.append("ok") or "Merged"))

        # Approach then occlude to 1 hand at touch
        engine.process_hands(
            [make_hand((1, 1, 1, 1, 1), palm_xy=(0.25, 0.5)), make_hand((1, 1, 1, 1, 1), palm_xy=(0.75, 0.5))],
            now=1.0,
        )
        engine.process_hands(
            [make_hand((1, 1, 1, 1, 1), palm_xy=(0.38, 0.5)), make_hand((1, 1, 1, 1, 1), palm_xy=(0.62, 0.5))],
            now=1.15,
        )
        res = engine.process_hands([make_hand((1, 1, 1, 1, 1), palm_xy=(0.50, 0.5))], now=1.25)
        self.assertEqual(res.gesture_name, "MERGE_FOLDERS")
        self.assertEqual(len(calls), 1)

        # Hold close for >= 0.45s after cooldown
        engine.process_hands(
            [make_hand((1, 1, 1, 1, 1), palm_xy=(0.38, 0.5)), make_hand((1, 1, 1, 1, 1), palm_xy=(0.62, 0.5))],
            now=5.0,
        )
        res_hold = engine.process_hands(
            [make_hand((1, 1, 1, 1, 1), palm_xy=(0.38, 0.5)), make_hand((1, 1, 1, 1, 1), palm_xy=(0.62, 0.5))],
            now=5.55,
        )
        self.assertEqual(res_hold.gesture_name, "MERGE_FOLDERS")
        self.assertEqual(len(calls), 2)

    def test_drag_drop_continues_when_index_bends_during_pinch(self) -> None:
        cfg = AppConfig(dry_run=True, tts_enabled=False)
        engine = GestureEngine(config=cfg)
        # Frame 1: Index up pointing at file
        r1 = engine.process_hands([make_hand((0, 1, 0, 0, 0), palm_xy=(0.3, 0.3), thumb_index_ratio=0.70)], now=1.0)
        self.assertEqual(r1.gesture_name, "CURSOR")
        # Frame 2..3: Index bends down to touch thumb (f[1] drops to 0) and holds > 0.42s
        engine.process_hands([make_hand((0, 0, 0, 0, 0), palm_xy=(0.3, 0.3), thumb_index_ratio=0.22)], now=1.1)
        r3 = engine.process_hands([make_hand((0, 0, 0, 0, 0), palm_xy=(0.5, 0.5), thumb_index_ratio=0.22)], now=1.6)
        self.assertEqual(r3.gesture_name, "DRAGGING")
        # Release pinch -> Drop
        r4 = engine.process_hands([make_hand((0, 1, 0, 0, 0), palm_xy=(0.6, 0.6), thumb_index_ratio=0.55)], now=1.7)
        self.assertEqual(r4.gesture_name, "DROP")


class TestHudEffects(unittest.TestCase):
    def test_hud_effects_renders_trail_ripples_flash_toast_and_gauge(self) -> None:
        from hand_tracking import draw_hud_overlay
        from hud_effects import HudEffectsEngine

        fx = HudEffectsEngine()
        frame = np.zeros((540, 960, 3), dtype=np.uint8)
        h1 = make_hand((0, 1, 0, 0, 0), palm_xy=(0.35, 0.5))
        h2 = make_hand((1, 1, 1, 1, 1), handedness="Left", palm_xy=(0.75, 0.5))

        # Cursor trail + click ripple
        draw_hud_overlay(frame, [h1], effects=fx, gesture_name="CURSOR")
        draw_hud_overlay(frame, [h1], effects=fx, gesture_name="LEFT_CLICK", action_triggered="Left Click")
        self.assertGreaterEqual(len(fx._trail), 1)
        self.assertGreaterEqual(len(fx._ripples), 1)
        self.assertIsNotNone(fx._toast)

        # Screenshot shutter flash + Volume gauge + Merge beam
        draw_hud_overlay(frame, [h1], effects=fx, gesture_name="SCREENSHOT", action_triggered="Screenshot saved: test.png")
        draw_hud_overlay(frame, [h1], mode_text="VOLUME", effects=fx, gesture_name="VOLUME_CONTROL", action_triggered="Volume: 72%")
        self.assertEqual(fx._level_percent, 72)
        draw_hud_overlay(frame, [h1, h2], effects=fx, gesture_name="MERGE_APPROACH", hold_progress=0.6)
        self.assertGreater(int(frame.sum()), 0)

    def test_open_folder_shortcut_and_selected_item_voice(self) -> None:
        cfg = AppConfig(dry_run=True, tts_enabled=False, ai_provider="offline")
        engine = GestureEngine(cfg)
        ai = AIAssistant(cfg)
        voice = VoiceAssistant(cfg, engine, ai)
        try:
            r1 = voice.handle_spoken_phrase("Jarvis open downloads")
            self.assertIn("Downloads", r1 or "")
            r2 = voice.handle_spoken_phrase("Jarvis open this")
            self.assertIn("Opened selected item", r2 or "")
        finally:
            voice.shutdown()


class TestBilingualWakeSleepAndAgent(unittest.TestCase):
    def test_uth_jao_and_so_jao_wake_sleep_exit(self) -> None:
        cfg = AppConfig(dry_run=True, tts_enabled=False, ai_provider="offline")
        events: List[str] = []
        voice = VoiceAssistant(
            cfg,
            GestureEngine(cfg),
            AIAssistant(cfg),
            on_wake_ui=lambda: events.append("wake"),
            on_sleep_ui=lambda: events.append("sleep"),
            on_close_app=lambda: events.append("close"),
        )
        try:
            # Hindi Devanagari wake up -> stays awake continuously
            r_wake = voice.handle_spoken_phrase("उठ जाओ जार्विस")
            self.assertIn("jaag gaya", (r_wake or "").lower())
            self.assertTrue(voice.is_awake)
            self.assertIn("wake", events)

            # Continuous command without repeating 'Jarvis'
            r_math = voice.handle_spoken_phrase("25 * 4")
            self.assertIn("100", r_math or "")

            # Sleep command -> minimizes and ignores non-wake commands
            r_sleep = voice.handle_spoken_phrase("सो जाओ")
            self.assertIn("sone", (r_sleep or "").lower())
            self.assertTrue(voice.is_sleeping)
            self.assertIn("sleep", events)
            self.assertIsNone(voice.handle_spoken_phrase("open chrome"))

            # Wake again via Romanized Hinglish
            r_wake2 = voice.handle_spoken_phrase("uth jao jarvis")
            self.assertFalse(voice.is_sleeping)
            self.assertEqual(events.count("wake"), 2)

            # Full exit command
            r_exit = voice.handle_spoken_phrase("band ho jao")
            self.assertIn("shutting down", (r_exit or "").lower())
            self.assertIn("close", events)
        finally:
            voice.shutdown()

    def test_hindi_intents_and_agent_tools(self) -> None:
        from ai import try_eval_math

        self.assertEqual(try_eval_math("250 plus 150"), "The answer is 400.")
        cfg = AppConfig(dry_run=True, tts_enabled=False, ai_provider="offline")
        ai = AIAssistant(cfg)
        voice = VoiceAssistant(cfg, GestureEngine(cfg), ai)
        try:
            voice.handle_spoken_phrase("uth jao jarvis")
            self.assertIn("Chrome", voice.handle_spoken_phrase("क्रोम खोलो") or "")
            self.assertIn("percent", voice.handle_spoken_phrase("आवाज़ बढ़ाओ") or "")
            self.assertIn("CPU", voice.handle_spoken_phrase("बैटरी कितनी है") or "")
            self.assertIn("Searching Google", voice.handle_spoken_phrase("google pe python tutorial search karo") or "")
            self.assertIn("YouTube", voice.handle_spoken_phrase("youtube pe arjit singh chalao") or "")
            self.assertIn("Typed:", voice.handle_spoken_phrase("type Hello Bhai") or "")
            self.assertIn("Create folder", voice.handle_spoken_phrase("naya folder TestProject banao") or "")

            # Verify agentic tool-execution handler directly
            self.assertIn("70", voice._run_agent_tool("set_volume", "70") or "")
            self.assertIn("Searching Google", voice._run_agent_tool("web_search", "python") or "")
        finally:
            voice.shutdown()

    def test_save_env_keys_round_trip(self) -> None:
        import os

        with tempfile.TemporaryDirectory() as tmp:
            env_file = Path(tmp) / ".env"
            prev = os.environ.get("GEMINI_API_KEY")
            try:
                cfg = AppConfig(gemini_api_key="test-gem-key", openai_api_key="", ollama_model="llama3.2")
                cfg.save_env_keys(env_file)
                content = env_file.read_text(encoding="utf-8")
                self.assertIn("GEMINI_API_KEY=test-gem-key", content)
                self.assertIn("OLLAMA_MODEL=llama3.2", content)
            finally:
                if prev is None:
                    os.environ.pop("GEMINI_API_KEY", None)
                else:
                    os.environ["GEMINI_API_KEY"] = prev

    def test_pinch_freeze_prevents_tap_drift(self) -> None:
        cfg = AppConfig(dry_run=True, tts_enabled=False)
        engine = GestureEngine(config=cfg)
        r1 = engine.process_hands([make_hand((0, 1, 0, 0, 0), palm_xy=(0.40, 0.40), thumb_index_ratio=0.75)], now=1.0)
        target_pos = r1.cursor_pos
        # Index bends down while approaching pinch (ratio <= 0.52) -> cursor stays frozen on target_pos
        r2 = engine.process_hands([make_hand((0, 1, 0, 0, 0), palm_xy=(0.45, 0.58), thumb_index_ratio=0.46)], now=1.05)
        self.assertEqual(r2.cursor_pos, target_pos)
        r3 = engine.process_hands([make_hand((0, 0, 0, 0, 0), palm_xy=(0.46, 0.62), thumb_index_ratio=0.25)], now=1.10)
        self.assertEqual(r3.cursor_pos, target_pos)
        r4 = engine.process_hands([make_hand((0, 1, 0, 0, 0), palm_xy=(0.45, 0.55), thumb_index_ratio=0.55)], now=1.20)
        self.assertEqual(r4.gesture_name, "LEFT_CLICK")

    def test_dwell_click_triggers_without_pinch(self) -> None:
        cfg = AppConfig(dry_run=True, tts_enabled=False, enable_dwell_click=True, dwell_click_seconds=0.8)
        engine = GestureEngine(config=cfg)
        r1 = engine.process_hands([make_hand((0, 1, 0, 0, 0), palm_xy=(0.50, 0.50), thumb_index_ratio=0.75)], now=1.0)
        self.assertEqual(r1.gesture_name, "CURSOR")
        r2 = engine.process_hands([make_hand((0, 1, 0, 0, 0), palm_xy=(0.50, 0.50), thumb_index_ratio=0.75)], now=1.5)
        self.assertGreater(r2.hold_progress, 0.4)
        r3 = engine.process_hands([make_hand((0, 1, 0, 0, 0), palm_xy=(0.50, 0.50), thumb_index_ratio=0.75)], now=1.9)
        self.assertEqual(r3.gesture_name, "LEFT_CLICK")
        self.assertEqual(r3.action_triggered, "Dwell Click")

    def test_one_euro_clutch_macros_and_screen_vision(self) -> None:
        from PIL import Image
        from mouse_control import OneEuroFilter

        f = OneEuroFilter(min_cutoff=1.0, beta=0.03)
        v1 = f.filter(100.0, now=1.0)
        v2 = f.filter(106.0, now=1.03)
        self.assertGreater(v2, v1)
        self.assertLess(v2, 106.0)

        cfg = AppConfig(dry_run=True, tts_enabled=False, ai_provider="offline")
        engine = GestureEngine(config=cfg)
        # Pinky-only clutch freezes cursor cleanly without triggering lock/delete
        r_ptr = engine.process_hands([make_hand((0, 1, 0, 0, 0), palm_xy=(0.40, 0.40))], now=1.0)
        r_clutch = engine.process_hands([make_hand((0, 0, 0, 0, 1), palm_xy=(0.70, 0.70))], now=1.1)
        self.assertEqual(r_clutch.gesture_name, "CLUTCH_PAUSE")
        self.assertEqual(r_clutch.cursor_pos, r_ptr.cursor_pos)

        ai = AIAssistant(cfg)
        voice = VoiceAssistant(cfg, engine, ai)
        try:
            voice.handle_spoken_phrase("uth jao jarvis")
            r_macro = voice.handle_spoken_phrase("coding mode")
            self.assertIn("Coding mode activated", r_macro or "")
            r_vis = voice.handle_spoken_phrase("what is on my screen")
            self.assertIn("Analyze screen", r_vis or "")

            with tempfile.TemporaryDirectory() as tmp:
                img_path = Path(tmp) / "shot.png"
                Image.new("RGB", (64, 64), (10, 20, 30)).save(img_path)
                out = ai.analyze_image(img_path)
                self.assertIn("Screen captured", out)
        finally:
            voice.shutdown()


class TestAerospaceUpgrades(unittest.TestCase):
    def test_custom_gesture_classifier_train_predict_open_set_and_engine(self) -> None:
        from custom_gestures import CustomGestureClassifier, extract_landmark_features

        with tempfile.TemporaryDirectory() as tmp:
            ds_path = Path(tmp) / "custom_gestures.json"
            mdl_path = Path(tmp) / "custom_gestures.pkl"
            clf = CustomGestureClassifier(dataset_path=ds_path, model_path=mdl_path)

            pose_a = make_hand((1, 0, 1, 0, 1), palm_xy=(0.5, 0.5), thumb_index_ratio=0.90)
            pose_b = make_hand((0, 0, 1, 1, 1), palm_xy=(0.45, 0.55), thumb_index_ratio=0.90)
            samples_a = [extract_landmark_features(pose_a) for _ in range(8)]
            samples_b = [extract_landmark_features(pose_b) for _ in range(8)]

            clf.add_gesture_samples("salute", samples_a, action_type="app", action_arg="calculator")
            clf.add_gesture_samples("trident", samples_b, action_type="command", action_arg="battery kitni hai")

            pred_a = clf.predict(pose_a)
            self.assertIsNotNone(pred_a)
            self.assertEqual(pred_a[0], "SALUTE")
            self.assertGreaterEqual(pred_a[1], 0.78)

            pred_b = clf.predict(pose_b)
            self.assertIsNotNone(pred_b)
            self.assertEqual(pred_b[0], "TRIDENT")

            # Open-set outlier rejection: skewed faraway landmarks must not match
            outlier = make_hand((1, 0, 1, 0, 1), palm_xy=(0.5, 0.5), thumb_index_ratio=0.90)
            bad_lms = [(x + (2.5 if idx % 2 == 0 else -1.5), y + 2.0, z) for idx, (x, y, z) in enumerate(outlier.landmarks)]
            outlier.landmarks = bad_lms
            self.assertIsNone(clf.predict(outlier))

            # Reload from disk
            reloaded = CustomGestureClassifier(dataset_path=ds_path, model_path=mdl_path)
            self.assertEqual(reloaded.predict(pose_a)[0], "SALUTE")

            # GestureEngine dispatch with hold gate
            cfg = AppConfig(dry_run=True)
            engine = GestureEngine(config=cfg, custom_classifier=reloaded)
            r1 = engine.process_hands([pose_a], now=1.0)
            self.assertEqual(r1.gesture_name, "HOLD_CUSTOM:SALUTE")
            r2 = engine.process_hands([pose_a], now=1.7)
            self.assertEqual(r2.gesture_name, "CUSTOM:SALUTE")
            self.assertIn("calculator", (r2.action_triggered or "").lower())

            # Deleting all gestures removes model file cleanly
            reloaded.delete_gesture("SALUTE")
            reloaded.delete_gesture("TRIDENT")
            self.assertFalse(mdl_path.exists())
            self.assertIsNone(reloaded.predict(pose_a))

    def test_mission_mode_spacecraft_and_two_hand_pinch_zoom(self) -> None:
        from mission_hud import SpacecraftRenderer

        renderer = SpacecraftRenderer()
        segs0 = renderer.project(640, 480)
        self.assertGreater(len(segs0), 15)
        renderer.set_attitude(42.0, 95.0)
        renderer.adjust_zoom(0.4)
        segs1 = renderer.project(640, 480)
        self.assertNotEqual(segs0, segs1)
        renderer.reset()
        self.assertEqual((renderer.pitch_deg, renderer.yaw_deg, renderer.zoom), (18.0, -28.0, 1.0))

        steers: List[Tuple[float, float]] = []
        zooms: List[float] = []
        resets: List[bool] = []
        cfg = AppConfig(dry_run=True)
        engine = GestureEngine(
            config=cfg,
            on_mission_steer=lambda x, y: steers.append((x, y)),
            on_mission_zoom=lambda dz: zooms.append(dz),
            on_mission_reset=lambda: resets.append(True),
        )
        engine.set_mode(InteractionMode.MISSION)

        # Steer & Pinky Clutch Freeze
        r_steer = engine.process_hands([make_hand((0, 1, 0, 0, 0), palm_xy=(0.62, 0.38))], now=1.0)
        self.assertEqual(r_steer.gesture_name, "MISSION_STEER")
        self.assertEqual(len(steers), 1)
        r_clutch = engine.process_hands([make_hand((0, 0, 0, 0, 1), palm_xy=(0.80, 0.80))], now=1.1)
        self.assertEqual(r_clutch.gesture_name, "CLUTCH_PAUSE")
        self.assertEqual(len(steers), 1)

        # Open Palm 0.5s reset
        engine.process_hands([make_hand((1, 1, 1, 1, 1))], now=2.0)
        r_reset = engine.process_hands([make_hand((1, 1, 1, 1, 1))], now=2.6)
        self.assertEqual(r_reset.gesture_name, "MISSION_RESET")
        self.assertEqual(len(resets), 1)

        # Two-Hand Pinch-to-Zoom in MISSION mode
        l1 = make_hand((1, 1, 0, 0, 0), handedness="Left", palm_xy=(0.35, 0.50), thumb_index_ratio=0.25)
        r1 = make_hand((0, 1, 0, 0, 0), handedness="Right", palm_xy=(0.65, 0.50), thumb_index_ratio=0.25)
        z_ready = engine.process_hands([l1, r1], now=3.0)
        self.assertEqual(z_ready.gesture_name, "PINCH_ZOOM_READY")

        l2 = make_hand((1, 1, 0, 0, 0), handedness="Left", palm_xy=(0.20, 0.50), thumb_index_ratio=0.25)
        r2 = make_hand((0, 1, 0, 0, 0), handedness="Right", palm_xy=(0.80, 0.50), thumb_index_ratio=0.25)
        z_spread = engine.process_hands([l2, r2], now=3.1)
        self.assertEqual(z_spread.gesture_name, "PINCH_ZOOM")
        self.assertGreater(zooms[0], 0.0)

        # Same Two-Hand Pinch-to-Zoom in MOUSE mode keeps MOUSE mode and triggers Zoom
        engine.set_mode(InteractionMode.MOUSE)
        engine.process_hands([l1, r1], now=4.0)
        z_mouse = engine.process_hands([l2, r2], now=4.1)
        self.assertEqual(z_mouse.mode, InteractionMode.MOUSE)
        self.assertIn("Zoom In", z_mouse.action_triggered or "")

    def test_reversible_organizer_and_passphrase_guard(self) -> None:
        from file_manager import FileManager

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            journal = root / "audit_journal.json"
            for fname in ("report.pdf", "photo.png", "notes.txt", "main.py", "pkg.zip", "app.lnk"):
                (root / fname).write_text("demo", encoding="utf-8")

            fm = FileManager(mouse=MouseController(dry_run=True))
            org_msg = fm.organize_folder(root, journal_path=journal)
            self.assertIn("Organized 5 files", org_msg)
            self.assertTrue((root / "PDFs" / "report.pdf").exists())
            self.assertTrue((root / "Images" / "photo.png").exists())
            self.assertTrue((root / "Documents" / "notes.txt").exists())
            self.assertTrue((root / "Code" / "main.py").exists())
            self.assertTrue((root / "Archives" / "pkg.zip").exists())
            self.assertTrue((root / "app.lnk").exists())

            rb_msg = fm.rollback_last_organize(journal_path=journal)
            self.assertIn("Rolled back 5 file", rb_msg)
            for fname in ("report.pdf", "photo.png", "notes.txt", "main.py", "pkg.zip", "app.lnk"):
                self.assertTrue((root / fname).exists())

        opened_mission = []
        cfg = AppConfig(dry_run=True, tts_enabled=False, ai_provider="offline", critical_passphrase="apollo")
        engine = GestureEngine(config=cfg)
        ai = AIAssistant(cfg)
        voice = VoiceAssistant(cfg, engine, ai, on_open_mission=lambda: opened_mission.append(True))
        try:
            self.assertIn("Safety passphrase required", voice.execute_command("delete file", speak_response=False))
            self.assertIn("Safety passphrase required", voice.execute_command("lock screen", speak_response=False))
            self.assertIn("Safety passphrase required", voice.execute_command("organize desktop", speak_response=False))
            allowed = voice.execute_command("delete file apollo", speak_response=False)
            self.assertNotIn("Safety passphrase required", allowed)
            m_msg = voice.execute_command("mission control", speak_response=False)
            self.assertEqual(engine.mode, InteractionMode.MISSION)
            self.assertEqual(opened_mission, [True])
            self.assertIn("Mission Control", m_msg)
        finally:
            voice.shutdown()


class TestDefenseGradeSuite(unittest.TestCase):
    def test_blackbox_sha256_chain_and_tamper_detection(self) -> None:
        from mission_security import BlackboxRecorder

        with tempfile.TemporaryDirectory() as tmp:
            log_file = Path(tmp) / "mission_blackbox.jsonl"
            bb = BlackboxRecorder(log_path=log_file)
            bb.record("GESTURE", mode="MOUSE", gesture="LEFT_CLICK", infer_ms=11.4, detail="Click target")
            bb.record("VOICE", mode="MISSION", gesture="VOICE_CMD", infer_ms=9.2, detail="mission control")
            bb.record("SECURITY", mode="MISSION", gesture="TWO_KEY_ARMED", infer_ms=14.8, detail="Armed 4s")

            ok, total, msg = bb.verify_chain()
            self.assertTrue(ok, msg)
            self.assertEqual(total, 3)

            stats = bb.stats()
            self.assertEqual(stats["samples"], 3.0)
            self.assertGreater(stats["p95_ms"], 10.0)

            # Tamper entry 1 and verify SHA-256 chain detects it
            lines = log_file.read_text(encoding="utf-8").splitlines()
            lines[1] = lines[1].replace("mission control", "tampered cmd")
            log_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

            ok_bad, seq_bad, err_msg = bb.verify_chain()
            self.assertFalse(ok_bad)
            self.assertEqual(seq_bad, 1)
            self.assertIn("tamper", err_msg.lower())

    def test_biometric_hand_auth_and_engine_block(self) -> None:
        from mission_security import BlackboxRecorder, OperatorBiometricAuth

        with tempfile.TemporaryDirectory() as tmp:
            bio_path = Path(tmp) / "operator_bio.json"
            bb = BlackboxRecorder(log_path=Path(tmp) / "bb.jsonl")
            auth = OperatorBiometricAuth(profile_path=bio_path)

            op_cursor = make_hand((0, 1, 0, 0, 0))
            op_spread = make_hand((1, 0, 1, 1, 1))
            auth.enroll([op_cursor])
            self.assertTrue(auth.is_enrolled)

            ok_same, dist_same = auth.verify(op_spread)
            self.assertTrue(ok_same, f"Same hand failed biometric check (dist={dist_same})")

            outsider = make_hand((0, 1, 0, 0, 0))
            lms = list(outsider.landmarks)
            lms[INDEX_MCP] = (lms[INDEX_MCP][0] - 0.14, lms[INDEX_MCP][1] + 0.05, 0.0)
            lms[PINKY_MCP] = (lms[PINKY_MCP][0] + 0.16, lms[PINKY_MCP][1] - 0.04, 0.0)
            lms[MIDDLE_PIP] = (lms[MIDDLE_PIP][0], lms[MIDDLE_PIP][1] - 0.12, 0.0)
            outsider.landmarks = lms
            ok_out, dist_out = auth.verify(outsider)
            self.assertFalse(ok_out, f"Outsider should fail biometric check (dist={dist_out})")

            cfg = AppConfig(dry_run=True, biometric_lock_enabled=True)
            engine = GestureEngine(config=cfg, biometric_auth=auth, blackbox=bb)
            res = engine.process_hands([outsider], now=1.0)
            self.assertEqual(res.gesture_name, "BIO_AUTH_DENIED")
            self.assertTrue(any(e["gesture"] == "BIO_AUTH_DENIED" for e in bb.tail(5)))

    def test_two_key_interlock_gesture_arm_and_voice_consume(self) -> None:
        import time as _t
        from mission_security import BlackboxRecorder, TwoKeyInterlock

        with tempfile.TemporaryDirectory() as tmp:
            interlock = TwoKeyInterlock(window_seconds=4.0)
            # Synthetic clock expiry unit check
            interlock.arm(now=10.0)
            self.assertTrue(interlock.is_armed(now=13.5))
            self.assertFalse(interlock.is_armed(now=14.5))
            interlock.disarm()

            bb = BlackboxRecorder(log_path=Path(tmp) / "bb.jsonl")
            cfg = AppConfig(dry_run=True, tts_enabled=False, two_key_interlock_enabled=True)
            engine = GestureEngine(config=cfg, interlock=interlock, blackbox=bb)
            ai = AIAssistant(cfg)
            voice = VoiceAssistant(cfg, engine, ai, interlock=interlock, blackbox=bb)
            try:
                blocked = voice.execute_command("delete file", speak_response=False)
                self.assertIn("Two-Key Interlock", blocked)

                # Hold Tactical Arm Salute (thumb + index + pinky) >= 0.45s
                t_now = _t.monotonic()
                engine.process_hands([make_hand((1, 1, 0, 0, 1))], now=t_now)
                armed_res = engine.process_hands([make_hand((1, 1, 0, 0, 1))], now=t_now + 0.55)
                self.assertEqual(armed_res.gesture_name, "TWO_KEY_ARMED")
                self.assertTrue(interlock.is_armed())

                # Voice command within window succeeds & consumes single-use arm
                allowed = voice.execute_command("delete file", speak_response=False)
                self.assertNotIn("Two-Key Interlock", allowed)
                self.assertFalse(interlock.is_armed())

                # Second call without re-arming is blocked again
                reblocked = voice.execute_command("delete file", speak_response=False)
                self.assertIn("Two-Key Interlock", reblocked)
            finally:
                voice.shutdown()

    def test_airgap_mode_blocks_cloud_ai_tts_and_google_stt(self) -> None:
        cfg = AppConfig(
            dry_run=True,
            airgap_mode=True,
            gemini_api_key="AIzaFakeKey",
            openai_api_key="sk-fake",
            ai_provider="gemini",
            tts_engine="edge",
            voice_engine="google",
        )
        ai = AIAssistant(cfg)
        self.assertIn(ai.active_provider(), ("ollama", "offline"))
        reply = ai.ask("Who won the orbital championship 2099?")
        self.assertIn("offline", reply.lower())

        engine = GestureEngine(config=cfg)
        voice = VoiceAssistant(cfg, engine, ai)
        try:
            self.assertTrue(voice.tts.airgap_mode)
            self.assertEqual(voice._transcribe(None, None), "")
        finally:
            voice.shutdown()

    def test_night_vision_clahe_and_glove_pinch_mode(self) -> None:
        from hand_tracking import calibrate_glove_pinch, preprocess_night_vision

        dark = np.full((120, 120, 3), 14, dtype=np.uint8)
        dark[40:80, 40:80] = 24
        enhanced = preprocess_night_vision(dark, gamma=1.5)
        self.assertEqual(enhanced.shape, dark.shape)
        self.assertEqual(enhanced.dtype, np.uint8)
        self.assertGreater(float(np.mean(enhanced)), float(np.mean(dark)) * 2.0)

        thresh = calibrate_glove_pinch([make_hand(thumb_index_ratio=0.36)])
        self.assertAlmostEqual(thresh, 0.46, places=2)

        cfg = AppConfig(dry_run=True, glove_mode=True, glove_pinch_ratio=0.45)
        engine = GestureEngine(config=cfg)
        engine.process_hands([make_hand((0, 1, 0, 0, 0), thumb_index_ratio=0.41)], now=1.0)
        res_click = engine.process_hands([make_hand((0, 1, 0, 0, 0), thumb_index_ratio=0.70)], now=1.15)
        self.assertEqual(res_click.gesture_name, "LEFT_CLICK")

    def test_mavlink_udp_telemetry_and_mission_uplinks(self) -> None:
        import math
        import socket
        import struct
        from telemetry_bridge import TelemetryBridge, parse_telemetry_packet

        # Construct binary MAVLink v1 ATTITUDE packet (msgid = 30)
        payload = struct.pack("<Iffffff", 1000, 0.25, 0.40, 1.50, 0.0, 0.0, 0.0)
        mav_pkt = bytes([0xFE, len(payload), 0, 1, 1, 30]) + payload + bytes([0x00, 0x00])
        parsed = parse_telemetry_packet(mav_pkt)
        self.assertIsNotNone(parsed)
        self.assertAlmostEqual(parsed["pitch_deg"], math.degrees(0.40), places=2)
        self.assertAlmostEqual(parsed["roll_deg"], math.degrees(0.25), places=2)

        bridge = TelemetryBridge()
        test_port = 14655
        started = bridge.start_udp(port=test_port)
        try:
            self.assertTrue(started)
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            try:
                sock.sendto(b'{"pitch": 27.5, "yaw": 120.0, "alt": 512.0, "battery": 88.0}', ("127.0.0.1", test_port))
            finally:
                sock.close()
            # Wait briefly for UDP thread
            import time as _t
            for _ in range(25):
                if bridge.get_state().packets_rx >= 1:
                    break
                _t.sleep(0.02)
            st = bridge.get_state()
            self.assertGreaterEqual(st.packets_rx, 1)
            self.assertAlmostEqual(st.pitch_deg, 27.5, places=1)
            self.assertAlmostEqual(st.altitude_m, 512.0, places=1)

            cfg = AppConfig(dry_run=True)
            engine = GestureEngine(config=cfg, on_mission_command=lambda c: bridge.send_command(c))
            engine.set_mode(InteractionMode.MISSION)
            engine.process_hands([make_hand((0, 1, 1, 0, 0))], now=1.0)
            hold_res = engine.process_hands([make_hand((0, 1, 1, 0, 0))], now=1.7)
            self.assertEqual(hold_res.gesture_name, "MISSION_HOLD")
            self.assertEqual(bridge.get_state().flight_mode, "WAYPOINT_HOLD")
        finally:
            bridge.stop()

    def test_throughput_and_false_positive_benchmark(self) -> None:
        import time as _t

        cfg = AppConfig(dry_run=True)
        engine = GestureEngine(config=cfg)
        false_actions = 0
        t0 = _t.perf_counter()
        t_sim = 10.0
        for i in range(1000):
            ratio = 0.62 + 0.08 * np.sin(i * 0.25)
            px = 0.5 + 0.08 * np.sin(i * 0.07)
            py = 0.5 + 0.08 * np.cos(i * 0.05)
            r = engine.process_hands([make_hand((0, 1, 0, 0, 0), palm_xy=(float(px), float(py)), thumb_index_ratio=float(ratio))], now=t_sim)
            t_sim += 0.03
            if r.action_triggered:
                false_actions += 1
        elapsed_ms = (_t.perf_counter() - t0) * 1000.0
        mean_ms = elapsed_ms / 1000.0
        self.assertEqual(false_actions, 0)
        self.assertLess(mean_ms, 2.0)

    def test_trained_hinglish_nlu_asr_scoring_and_voice_trainer(self) -> None:
        from voice import _prepare_tts_text
        from voice_nlu import (
            VoiceTrainer,
            clean_search_topic,
            normalize_bilingual,
            pick_best_transcript,
            resolve_app_fuzzy,
        )

        # ASR phonetic + Devanagari corrections
        self.assertIn("notepad", normalize_bilingual("भाई note pad khol de"))
        self.assertEqual(normalize_bilingual("utha jao jarves"), "uth jao jarves")
        self.assertIn("volume up", normalize_bilingual("awaaj badao"))
        self.assertEqual(clean_search_topic("bhai mujhe batao ki black hole kya hota hai"), "black hole")
        self.assertEqual(resolve_app_fuzzy("calculater", ["chrome", "calculator", "notepad"]), "calculator")

        # Dual EN+HI candidate scoring picks meaningful Hinglish over noisy gibberish
        best = pick_best_transcript([
            ("by note that call", 0.72),
            ("भाई नोटपैड खोलो", 0.70),
        ])
        self.assertEqual(best, "भाई नोटपैड खोलो")

        # Speech cleaner strips markdown/links cleanly
        self.assertEqual(_prepare_tts_text("**Hello** check [docs](https://example.com) `code`"), "Hello check docs code")

        # Custom VoiceTrainer rule training & VoiceAssistant casual Hinglish execution
        with tempfile.TemporaryDirectory() as tmp:
            trainer = VoiceTrainer(rules_path=Path(tmp) / "vt.json")
            cfg = AppConfig(dry_run=True, tts_enabled=False, ai_provider="offline")
            eng = GestureEngine(config=cfg)
            ai = AIAssistant(cfg)
            voice = VoiceAssistant(cfg, eng, ai)
            voice.trainer = trainer
            try:
                msg_learn = voice.execute_command("train kaam shuru karo to coding mode", speak_response=False)
                self.assertIn("Learned voice rule", msg_learn)
                r_custom = voice.execute_command("bhai kaam shuru karo", speak_response=False)
                self.assertIn("Coding mode activated", r_custom)

                r_casual = voice.execute_command("bhai note pad khol de yaar", speak_response=False)
                self.assertIn("notepad", r_casual.lower())

                r_scroll = voice.execute_command("neeche scroll karo", speak_response=False)
                self.assertEqual(r_scroll, "Scrolled down.")
            finally:
                voice.shutdown()


if __name__ == "__main__":
    unittest.main()
