"""GestureJARVIS Command Center GUI and main application loop."""

from __future__ import annotations

import argparse
import math
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, scrolledtext
from typing import List, Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from ai import AIAssistant
from config import BUNDLE_DIR, AppConfig
from custom_gestures import CustomGestureClassifier, extract_landmark_features
from gestures import GestureEngine, GestureResult, InteractionMode
from hand_tracking import HandData, HandTracker, calibrate_glove_pinch, draw_hud_overlay
from hud_effects import HudEffectsEngine
from mini_hud import MiniHudOverlay
from mission_hud import MissionControlWindow
from mission_security import BlackboxRecorder, OperatorBiometricAuth, TwoKeyInterlock
from telemetry_bridge import TelemetryBridge
from virtual_keyboard import VirtualKeyboardWindow
from voice import VoiceAssistant

try:
    import customtkinter as ctk  # type: ignore
except Exception:
    ctk = None


BG_DARK = "#070d17"
BG_PANEL = "#0e1726"
BG_CARD = "#142238"
ACCENT = "#00e5ff"
ACCENT_ALT = "#00b8d4"
TEXT_MAIN = "#e6f7ff"
TEXT_MUTED = "#7fa3be"


GESTURE_GUIDE = (
    "=== MOUSE MODE (Default) ===\n"
    "• Index Finger Up         -> Move Cursor\n"
    "• Thumb+Index Pinch Tap   -> Left Click\n"
    "• Rapid Double Pinch      -> Double Click\n"
    "• Pinch & Hold + Move     -> Drag & Drop Files\n"
    "• Index+Middle Closed     -> Right Click\n"
    "• Index+Middle Move Up/Dn -> Scroll Up / Down\n"
    "• Two-Finger Swipe L / R  -> Undo (Ctrl+Z) / Redo (Ctrl+Y)\n"
    "• Three Fingers Up (Hold) -> Copy (Ctrl+C)\n"
    "• Four Fingers Up (Hold)  -> Paste (Ctrl+V)\n"
    "• Thumb+Pinky (Hold)      -> Delete Selected File\n"
    "• Victory Sign V (Hold)   -> Save Screenshot\n"
    "• Five Fingers Swipe Left -> Task Switch (Alt+Tab)\n"
    "• Five Fingers Swipe Down -> Minimize All (Win+D)\n"
    "• Rock Sign (Index+Pinky) -> Toggle Virtual Keyboard\n"
    "• Pinky Only Up           -> Mouse-Lift Clutch (Pause Cursor)\n"
    "• Closed Fist (Hold 2.0s) -> Lock Screen\n"
    "• Two Open Hands Together -> Merge 2 Selected Folders\n\n"
    "=== VOICE & AI EXTRAS ===\n"
    "• Wake / Sleep / Exit     -> 'Uth jao Jarvis' / 'So jao' / 'Band ho jao'\n"
    "• Screen Vision AI        -> 'What is on my screen?' / 'Explain this error'\n"
    "• Workflow Macros         -> 'Coding mode' / 'Study mode' / 'Meeting mode'\n\n"
    "=== DEDICATED MODES (HUD / Voice / Left-Hand Modifier) ===\n"
    "• VOLUME Mode (Left Thumb+Index)  -> Pinch distance = Volume\n"
    "• BRIGHTNESS Mode (Left 3-Finger) -> Hand height = Brightness\n"
    "• MEDIA Mode (Left 2-Finger)      -> Palm=Play/Pause, Swipe=Next/Prev\n"
    "• APPS Mode (Left Rock Sign)      -> 1=Chrome, 2=VS Code, 3=Explorer, 4=Calc, 5=Notepad\n"
    "• Two-Hand Pinch In/Out          -> Pinch-to-Zoom (Ctrl+Wheel / 3D Mission Zoom)\n"
    "• MISSION Mode                   -> Steer 3D Spacecraft (Open Palm 0.5s = Reset)\n"
    "• Gesture Studio                 -> Train custom ML hand poses to any action\n"
)


class GestureJarvisApp:
    """Tkinter/CustomTkinter HUD controlling webcam tracking, gestures, voice, and AI."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.root = ctk.CTk() if ctk is not None else tk.Tk()
        if ctk is not None:
            ctk.set_appearance_mode("dark")
            ctk.set_default_color_theme("dark-blue")

        self.root.title("JARVIS // AI Gesture & Voice Desktop Assistant")
        self.root.geometry("1260x760")
        self.root.minsize(1040, 680)
        self.root.configure(bg=BG_DARK)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._apply_window_icon()
        self._tray_icon = None

        self._ui_queue: queue.Queue[tuple] = queue.Queue()
        self._started_dry_run = bool(config.dry_run)
        self._camera_running = False
        self._gesture_active = True
        self._merging_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._camera_thread: Optional[threading.Thread] = None
        self._photo_ref: Optional[ImageTk.PhotoImage] = None
        self._hud_effects = HudEffectsEngine()
        self._reactor_angle: float = 0.0
        self._studio_lock = threading.Lock()
        self._capture_active = False
        self._capture_goal = 30
        self._capture_samples: List[np.ndarray] = []
        self._bio_capture_active = False
        self._bio_capture_samples: List[HandData] = []
        self._glove_capture_active = False
        self._glove_capture_samples: List[HandData] = []
        self._active_tracker: Optional[HandTracker] = None

        self.blackbox = BlackboxRecorder()
        self.biometric_auth = OperatorBiometricAuth()
        self.interlock = TwoKeyInterlock()
        self.telemetry_bridge = TelemetryBridge()

        self.ai = AIAssistant(config)
        self.custom_classifier = CustomGestureClassifier()
        self.engine = GestureEngine(
            config=config,
            on_toggle_keyboard=self._toggle_keyboard_from_thread,
            on_keyboard_hover=self._hover_keyboard_from_thread,
            on_keyboard_press=self._press_keyboard_from_thread,
            on_merge_folders=self._merge_folders_from_thread,
            on_event=self.log_message,
            custom_classifier=self.custom_classifier,
            on_custom_action=self._handle_custom_gesture_action,
            on_mission_steer=lambda nx, ny: self._ui_queue.put(("mission_steer", nx, ny)),
            on_mission_zoom=lambda dz: self._ui_queue.put(("mission_zoom", dz)),
            on_mission_reset=lambda: self._ui_queue.put(("mission_reset",)),
            biometric_auth=self.biometric_auth,
            interlock=self.interlock,
            on_mission_command=self._handle_mission_uplink,
            blackbox=self.blackbox,
        )
        self.keyboard = VirtualKeyboardWindow(
            parent=self.root,
            mouse=self.engine.mouse,
            on_close=self._on_keyboard_closed,
        )
        self.mini_hud = MiniHudOverlay(self.root)
        self.mission_hud = MissionControlWindow(
            self.root,
            telemetry=self.telemetry_bridge,
            udp_port=config.telemetry_udp_port,
            on_command=self.log_message,
        )
        self.voice = VoiceAssistant(
            config=config,
            engine=self.engine,
            ai=self.ai,
            on_log=self.log_message,
            on_toggle_keyboard=self._set_keyboard_from_thread,
            on_pick_pdf=self._pick_pdf_sync,
            on_wake_ui=self._wake_ui_from_thread,
            on_sleep_ui=self._sleep_ui_from_thread,
            on_close_app=self._close_app_from_thread,
            on_open_mission=lambda: self.root.after(0, self.open_mission_control),
            interlock=self.interlock,
            blackbox=self.blackbox,
            on_mission_command=self._handle_mission_uplink,
        )

        # Tk variables
        self.var_dry_run = tk.BooleanVar(value=config.dry_run)
        self.var_lock_enabled = tk.BooleanVar(value=config.enable_lock_gesture)
        self.var_tts_enabled = tk.BooleanVar(value=config.tts_enabled)
        self.var_voice_enabled = tk.BooleanVar(value=config.voice_enabled)
        self.var_mirror = tk.BooleanVar(value=config.mirror_camera)
        self.var_landmarks = tk.BooleanVar(value=config.show_hud_landmarks)
        self.var_gesture_active = tk.BooleanVar(value=True)
        self.var_dwell_click = tk.BooleanVar(value=config.enable_dwell_click)
        self.var_mini_hud = tk.BooleanVar(value=config.enable_mini_hud)
        self.var_airgap = tk.BooleanVar(value=config.airgap_mode)
        self.var_night_vision = tk.BooleanVar(value=config.night_vision_enabled)
        self.var_glove_mode = tk.BooleanVar(value=config.glove_mode)
        self.var_biometric = tk.BooleanVar(value=config.biometric_lock_enabled)
        self.var_two_key = tk.BooleanVar(value=config.two_key_interlock_enabled)
        self.var_voice_lang = tk.StringVar(value=config.voice_language)
        self.var_status = tk.StringVar(value="IDLE // Ready")
        self.var_mode = tk.StringVar(value=InteractionMode.MOUSE.value)

        self._build_ui()
        self._poll_ui_queue()
        self._animate_reactor()

        self.log_message(f"JARVIS initialized (AI backend: {self.ai.active_provider().upper()}).")
        self._init_tray_icon()
        self.voice.start_listening()
        if self.config.tts_enabled and not self.config.dry_run:
            self.voice.tts.speak("Hello! Jarvis is online and ready.")

    def _build_ui(self) -> None:
        # Top Header
        header = tk.Frame(self.root, bg=BG_PANEL, height=54)
        header.pack(fill=tk.X, side=tk.TOP)
        tk.Label(
            header,
            text="J.A.R.V.I.S  //  AI GESTURE DESKTOP ASSISTANT",
            bg=BG_PANEL,
            fg=ACCENT,
            font=("Segoe UI", 14, "bold"),
            padx=16,
        ).pack(side=tk.LEFT, pady=12)

        self._make_btn(header, "Settings", self.open_settings_dialog).pack(side=tk.RIGHT, padx=(0, 12), pady=10)
        self._make_btn(header, "Security & Blackbox", self.open_security_dialog).pack(side=tk.RIGHT, padx=(0, 6), pady=10)
        self._make_btn(header, "Gesture Studio", self.open_gesture_studio).pack(side=tk.RIGHT, padx=(0, 6), pady=10)
        self._make_btn(header, "3D Mission Twin", self.open_mission_control, accent=True).pack(side=tk.RIGHT, padx=(0, 6), pady=10)

        tk.Label(
            header,
            textvariable=self.var_status,
            bg=BG_PANEL,
            fg=TEXT_MAIN,
            font=("Consolas", 10),
            padx=12,
        ).pack(side=tk.RIGHT, pady=12)

        # Main split container
        main = tk.Frame(self.root, bg=BG_DARK)
        main.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        # Left column: Webcam Feed + Controls
        left_col = tk.Frame(main, bg=BG_DARK)
        left_col.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))

        cam_frame = tk.Frame(left_col, bg="#03070e", highlightbackground=ACCENT_ALT, highlightthickness=1)
        cam_frame.pack(fill=tk.BOTH, expand=True)

        self.video_label = tk.Label(
            cam_frame,
            text="Camera Feed Offline\nClick 'Start Camera' to begin gesture tracking",
            bg="#03070e",
            fg=TEXT_MUTED,
            font=("Segoe UI", 12),
        )
        self.video_label.pack(fill=tk.BOTH, expand=True)

        # Camera toolbar
        cam_bar = tk.Frame(left_col, bg=BG_PANEL, pady=8, padx=8)
        cam_bar.pack(fill=tk.X, pady=(8, 0))

        self.btn_camera = self._make_btn(cam_bar, "Start Camera", self.toggle_camera, accent=True)
        self.btn_camera.pack(side=tk.LEFT, padx=4)

        self._make_check(cam_bar, "Gestures Active", self.var_gesture_active, self._sync_toggles).pack(side=tk.LEFT, padx=6)
        self._make_check(cam_bar, "Dwell Click", self.var_dwell_click, self._sync_toggles).pack(side=tk.LEFT, padx=4)
        self._make_check(cam_bar, "Mini HUD", self.var_mini_hud, self._sync_toggles).pack(side=tk.LEFT, padx=4)
        self._make_check(cam_bar, "Mirror", self.var_mirror, self._sync_toggles).pack(side=tk.LEFT, padx=4)
        self._make_check(cam_bar, "Landmarks", self.var_landmarks, self._sync_toggles).pack(side=tk.LEFT, padx=6)
        self._make_check(cam_bar, "Dry Run", self.var_dry_run, self._sync_toggles).pack(side=tk.LEFT, padx=6)
        self._make_check(cam_bar, "Fist Lock", self.var_lock_enabled, self._sync_toggles).pack(side=tk.LEFT, padx=6)
        self._make_check(cam_bar, "TTS", self.var_tts_enabled, self._sync_toggles).pack(side=tk.LEFT, padx=6)
        self._make_check(cam_bar, "Voice Mic", self.var_voice_enabled, self._sync_toggles).pack(side=tk.LEFT, padx=6)

        self._make_btn(cam_bar, "Gesture Guide", self.show_gesture_guide).pack(side=tk.RIGHT, padx=4)

        # Tactical Defense & Aerospace Bar
        cam_bar2 = tk.Frame(left_col, bg="#0b1524", pady=4, padx=8)
        cam_bar2.pack(fill=tk.X, pady=(4, 0))
        self._make_check(cam_bar2, "Night-Ops CLAHE", self.var_night_vision, self._sync_toggles).pack(side=tk.LEFT, padx=6)
        self._make_check(cam_bar2, "Glove Mode", self.var_glove_mode, self._sync_toggles).pack(side=tk.LEFT, padx=6)
        self._make_check(cam_bar2, "Air-Gap (Offline)", self.var_airgap, self._sync_toggles).pack(side=tk.LEFT, padx=6)
        self._make_check(cam_bar2, "Biometric Lock", self.var_biometric, self._sync_toggles).pack(side=tk.LEFT, padx=6)
        self._make_check(cam_bar2, "Two-Key Interlock", self.var_two_key, self._sync_toggles).pack(side=tk.LEFT, padx=6)

        # Right column: Modes, Quick Launchers, Voice/AI Console
        right_col = tk.Frame(main, bg=BG_DARK, width=420)
        right_col.pack(side=tk.RIGHT, fill=tk.Y)
        right_col.pack_propagate(False)

        # Mode Selector Card
        mode_card = self._make_card(right_col, "INTERACTION MODE")
        mode_grid = tk.Frame(mode_card, bg=BG_CARD)
        mode_grid.pack(fill=tk.X, padx=8, pady=(0, 8))

        self._mode_buttons = {}
        for idx, m in enumerate(InteractionMode):
            btn = self._make_btn(mode_grid, m.value, lambda mode=m: self.select_mode(mode))
            btn.grid(row=idx // 3, column=idx % 3, padx=4, pady=4, sticky="ew")
            mode_grid.columnconfigure(idx % 3, weight=1)
            self._mode_buttons[m] = btn
        self._refresh_mode_buttons()

        # Quick Actions & App Launcher Card
        actions_card = self._make_card(right_col, "QUICK LAUNCH & DESKTOP CONTROLS")
        act_grid = tk.Frame(actions_card, bg=BG_CARD)
        act_grid.pack(fill=tk.X, padx=8, pady=(0, 8))

        quick_items = [
            ("Chrome", lambda: self._run_quick("open chrome")),
            ("VS Code", lambda: self._run_quick("open vscode")),
            ("Explorer", lambda: self._run_quick("open explorer")),
            ("Calculator", lambda: self._run_quick("open calculator")),
            ("Notepad", lambda: self._run_quick("open notepad")),
            ("Screenshot", lambda: self._run_quick("screenshot")),
            ("Keyboard", self.toggle_keyboard_ui),
            ("Show Desktop", lambda: self._run_quick("minimize all")),
            ("Play / Pause", lambda: self._run_quick("play pause")),
            ("Merge Folders", lambda: self._run_quick("merge folders")),
            ("Organize Desk", lambda: self._run_quick("organize desktop")),
            ("Rollback Org", lambda: self._run_quick("rollback organize")),
            ("Coding Mode", lambda: self._run_quick("coding mode")),
            ("Test Voice", lambda: self.voice.execute_command("hello", speak_response=True)),
            ("Open Shots", self.open_screenshots_folder),
        ]
        for idx, (label, fn) in enumerate(quick_items):
            b = self._make_btn(act_grid, label, fn)
            b.grid(row=idx // 3, column=idx % 3, padx=4, pady=3, sticky="ew")
            act_grid.columnconfigure(idx % 3, weight=1)

        # JARVIS AI & Voice Console Card
        ai_card = self._make_card(right_col, "JARVIS VOICE & AI ASSISTANT", expand=True)

        # Animated Arc Reactor + Live Audio Equalizer strip
        self.reactor_canvas = tk.Canvas(
            ai_card,
            height=74,
            bg="#091321",
            highlightthickness=1,
            highlightbackground="#173859",
        )
        self.reactor_canvas.pack(fill=tk.X, padx=8, pady=(0, 6))

        input_row = tk.Frame(ai_card, bg=BG_CARD)
        input_row.pack(fill=tk.X, padx=8, pady=(0, 6))

        self.cmd_entry = tk.Entry(
            input_row,
            bg="#091321",
            fg=TEXT_MAIN,
            insertbackground=ACCENT,
            relief=tk.FLAT,
            font=("Segoe UI", 10),
        )
        self.cmd_entry.pack(side=tk.LEFT, fill=tk.X, expand=True, ipady=6, padx=(0, 6))
        self.cmd_entry.bind("<Return>", lambda _e: self.submit_text_command())

        self._make_btn(input_row, "Send", self.submit_text_command, accent=True).pack(side=tk.LEFT, padx=(0, 4))
        self._make_btn(input_row, "PDF", self.summarize_pdf_dialog).pack(side=tk.LEFT, padx=(0, 4))
        self._make_btn(input_row, "Train Voice", self.open_voice_trainer_dialog).pack(side=tk.LEFT)

        lang_row = tk.Frame(ai_card, bg=BG_CARD)
        lang_row.pack(fill=tk.X, padx=8, pady=(0, 4))
        tk.Label(lang_row, text="Voice Lang:", bg=BG_CARD, fg=TEXT_MUTED, font=("Segoe UI", 8)).pack(side=tk.LEFT)
        for lbl, val in (("Auto (EN+HI)", "auto"), ("English", "en-IN"), ("Hindi", "hi-IN")):
            tk.Radiobutton(
                lang_row,
                text=lbl,
                value=val,
                variable=self.var_voice_lang,
                command=self._sync_voice_lang,
                bg=BG_CARD,
                fg=TEXT_MAIN,
                selectcolor="#091321",
                activebackground=BG_CARD,
                activeforeground=ACCENT,
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=4)

        self.log_box = scrolledtext.ScrolledText(
            ai_card,
            bg="#060c16",
            fg="#bfefff",
            insertbackground=ACCENT,
            relief=tk.FLAT,
            font=("Consolas", 9),
            wrap=tk.WORD,
            state=tk.DISABLED,
        )
        self.log_box.pack(fill=tk.BOTH, expand=True, padx=8, pady=(0, 8))

    def _make_card(self, parent: tk.Misc, title: str, expand: bool = False) -> tk.Frame:
        card = tk.Frame(parent, bg=BG_CARD, highlightbackground="#1f3b5c", highlightthickness=1)
        card.pack(fill=tk.BOTH if expand else tk.X, expand=expand, pady=(0, 10))
        tk.Label(
            card,
            text=title,
            bg=BG_CARD,
            fg=ACCENT,
            font=("Segoe UI", 9, "bold"),
            anchor="w",
            padx=10,
            pady=6,
        ).pack(fill=tk.X)
        return card

    def _make_btn(self, parent: tk.Misc, text: str, command, accent: bool = False) -> tk.Button:
        bg = ACCENT_ALT if accent else "#1a2f4a"
        fg = "#04101c" if accent else TEXT_MAIN
        return tk.Button(
            parent,
            text=text,
            command=command,
            bg=bg,
            fg=fg,
            activebackground=ACCENT,
            activeforeground="#04101c",
            relief=tk.FLAT,
            font=("Segoe UI", 9, "bold"),
            padx=10,
            pady=5,
            cursor="hand2",
        )

    def _make_check(self, parent: tk.Misc, text: str, var: tk.BooleanVar, cmd) -> tk.Checkbutton:
        return tk.Checkbutton(
            parent,
            text=text,
            variable=var,
            command=cmd,
            bg=BG_PANEL,
            fg=TEXT_MAIN,
            selectcolor="#091321",
            activebackground=BG_PANEL,
            activeforeground=ACCENT,
            font=("Segoe UI", 9),
        )

    def _sync_toggles(self) -> None:
        self._gesture_active = self.var_gesture_active.get()
        self.config.enable_dwell_click = self.var_dwell_click.get()
        self.config.enable_mini_hud = self.var_mini_hud.get()
        if not self.config.enable_mini_hud:
            self.mini_hud.hide()
        elif self._camera_running:
            self.mini_hud.show()
        self.config.mirror_camera = self.var_mirror.get()
        self.config.show_hud_landmarks = self.var_landmarks.get()
        self.config.dry_run = self.var_dry_run.get()
        self.config.enable_lock_gesture = self.var_lock_enabled.get()
        self.config.tts_enabled = self.var_tts_enabled.get()
        want_voice = self.var_voice_enabled.get()
        if want_voice != self.config.voice_enabled:
            self.config.voice_enabled = want_voice
            if want_voice:
                self.voice.start_listening()
            else:
                self.voice.stop_listening()
                self.log_message("Voice mic paused.")
        self.config.airgap_mode = self.var_airgap.get()
        self.config.night_vision_enabled = self.var_night_vision.get()
        self.config.glove_mode = self.var_glove_mode.get()
        self.config.biometric_lock_enabled = self.var_biometric.get()
        self.config.two_key_interlock_enabled = self.var_two_key.get()

        if self._active_tracker is not None:
            self._active_tracker.night_vision = self.config.night_vision_enabled
            self._active_tracker.night_gamma = self.config.night_vision_gamma
            self._active_tracker.airgap_mode = self.config.airgap_mode

        self.engine.mouse.dry_run = self.config.dry_run
        self.engine.volume.dry_run = self.config.dry_run
        self.engine.brightness.dry_run = self.config.dry_run
        self.engine.launcher.dry_run = self.config.dry_run
        self.engine.screenshot.dry_run = self.config.dry_run
        self.voice.tts.enabled = self.config.tts_enabled
        self.voice.tts.dry_run = self.config.dry_run
        self.voice.tts.airgap_mode = self.config.airgap_mode

    def _handle_mission_uplink(self, cmd_name: str) -> str:
        msg = self.telemetry_bridge.send_command(cmd_name)
        self.blackbox.record("TELEMETRY", mode=self.engine.mode.value, gesture=cmd_name, detail=msg)
        return msg

    def open_security_dialog(self) -> None:
        """Open Tactical Security, Air-Gap Compliance, Biometric Auth & SHA-256 Blackbox Audit modal."""
        win = tk.Toplevel(self.root)
        win.title("JARVIS // Tactical Security & Blackbox Flight Recorder")
        win.configure(bg=BG_DARK)
        win.geometry("680x580")
        win.transient(self.root)

        panel = tk.Frame(win, bg=BG_PANEL, padx=14, pady=12)
        panel.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        stats = self.blackbox.stats()
        bio_stat = "ENROLLED" if self.biometric_auth.is_enrolled else "NOT ENROLLED"
        var_info = tk.StringVar(
            value=(
                f"Latency p50={stats['p50_ms']:.1f}ms | p95={stats['p95_ms']:.1f}ms | "
                f"Biometric={bio_stat} | Glove Pinch={self.config.glove_pinch_ratio:.2f}"
            )
        )
        tk.Label(panel, textvariable=var_info, bg="#091321", fg=ACCENT, font=("Consolas", 9), anchor="w", padx=8, pady=8).pack(fill=tk.X, pady=(0, 8))

        toggles = tk.Frame(panel, bg=BG_PANEL)
        toggles.pack(fill=tk.X, pady=(0, 8))
        self._make_check(toggles, "Air-Gap (Zero Cloud/Network)", self.var_airgap, self._sync_toggles).pack(anchor="w")
        self._make_check(toggles, "Operator Biometric Hand Auth", self.var_biometric, self._sync_toggles).pack(anchor="w")
        self._make_check(toggles, "Two-Key Interlock (Thumb+Idx+Pinky 0.45s arm)", self.var_two_key, self._sync_toggles).pack(anchor="w")
        self._make_check(toggles, "Night-Ops CLAHE + Gamma Vision", self.var_night_vision, self._sync_toggles).pack(anchor="w")
        self._make_check(toggles, "Glove Pinch Threshold Adaptation", self.var_glove_mode, self._sync_toggles).pack(anchor="w")

        audit_box = scrolledtext.ScrolledText(panel, bg="#060c16", fg="#bfefff", font=("Consolas", 8), height=14, relief=tk.FLAT)
        audit_box.pack(fill=tk.BOTH, expand=True, pady=(4, 10))

        def _refresh_log() -> None:
            audit_box.configure(state=tk.NORMAL)
            audit_box.delete("1.0", tk.END)
            for row in self.blackbox.tail(35):
                audit_box.insert(
                    tk.END,
                    f"[{row.get('seq')}] {row.get('event_type'):<9} | {row.get('gesture'):<16} | "
                    f"{row.get('detail', '')[:54]} | #{str(row.get('hash', ''))[:10]}\n",
                )
            audit_box.configure(state=tk.DISABLED)

        def _verify_chain() -> None:
            ok, n, msg = self.blackbox.verify_chain()
            var_info.set(msg)
            self.log_message(f"BLACKBOX AUDIT: {msg}")
            if not ok:
                messagebox.showwarning("Blackbox Tamper Check", msg, parent=win)
            _refresh_log()

        def _enroll_bio() -> None:
            if not self._camera_running:
                var_info.set("Start Camera first to capture 15 hand frames for Operator Biometrics.")
                return
            with self._studio_lock:
                self._bio_capture_samples = []
                self._bio_capture_active = True
            var_info.set("Capturing 15 hand geometry frames... hold open hand toward camera.")

            def _poll_bio() -> None:
                if not win.winfo_exists():
                    return
                with self._studio_lock:
                    cnt = len(self._bio_capture_samples)
                    active = self._bio_capture_active
                    samples = list(self._bio_capture_samples)
                if active:
                    var_info.set(f"Biometric Enrollment: {cnt} / 15 frames...")
                    win.after(80, _poll_bio)
                elif len(samples) >= 5:
                    self.biometric_auth.enroll(samples)
                    self.var_biometric.set(True)
                    self._sync_toggles()
                    self.blackbox.record("SECURITY", gesture="BIO_ENROLLED", detail=f"Enrolled from {len(samples)} frames")
                    var_info.set(f"Operator Biometric ENROLLED ({len(samples)} frames) & Lock Enabled.")
                    _refresh_log()

            win.after(80, _poll_bio)

        def _calibrate_glove() -> None:
            if not self._camera_running:
                var_info.set("Start Camera first and hold a gloved closed pinch for calibration.")
                return
            with self._studio_lock:
                self._glove_capture_samples = []
                self._glove_capture_active = True
            var_info.set("Glove Calibration: hold closed thumb+index pinch (15 frames)...")

            def _poll_glv() -> None:
                if not win.winfo_exists():
                    return
                with self._studio_lock:
                    cnt = len(self._glove_capture_samples)
                    active = self._glove_capture_active
                    samples = list(self._glove_capture_samples)
                if active:
                    var_info.set(f"Glove Pinch Calibration: {cnt} / 15 frames...")
                    win.after(80, _poll_glv)
                elif len(samples) >= 5:
                    thresh = calibrate_glove_pinch(samples)
                    self.config.glove_pinch_ratio = thresh
                    self.var_glove_mode.set(True)
                    self._sync_toggles()
                    var_info.set(f"Glove Mode calibrated: pinch_ratio={thresh:.3f} (Active).")

            win.after(80, _poll_glv)

        def _clear_bio() -> None:
            self.biometric_auth.clear_profile()
            self.var_biometric.set(False)
            self._sync_toggles()
            var_info.set("Operator Biometric profile cleared.")

        row1 = tk.Frame(panel, bg=BG_PANEL)
        row1.pack(fill=tk.X)
        self._make_btn(row1, "Verify SHA-256 Chain", _verify_chain, accent=True).pack(side=tk.LEFT, padx=(0, 6))
        self._make_btn(row1, "Enroll Biometric Hand", _enroll_bio).pack(side=tk.LEFT, padx=6)
        self._make_btn(row1, "Calibrate Glove", _calibrate_glove).pack(side=tk.LEFT, padx=6)
        self._make_btn(row1, "Clear Bio", _clear_bio).pack(side=tk.LEFT, padx=6)
        self._make_btn(row1, "Close", win.destroy).pack(side=tk.RIGHT)
        _refresh_log()

    def select_mode(self, mode: InteractionMode) -> None:
        self.engine.set_mode(mode)
        if mode == InteractionMode.KEYBOARD:
            self.keyboard.show()
            self.engine.keyboard_visible = True
        elif mode == InteractionMode.MISSION:
            self.mission_hud.show()
        self._refresh_mode_buttons()

    def open_mission_control(self) -> None:
        """Open the 3D Spacecraft Digital Twin and switch tracking into MISSION mode."""
        self.engine.set_mode(InteractionMode.MISSION)
        self.mission_hud.show()
        self._refresh_mode_buttons()

    def _handle_custom_gesture_action(self, act_type: str, act_arg: str) -> str:
        kind = act_type.strip().lower()
        if kind == "command" and act_arg.strip():
            return self.voice.execute_command(act_arg.strip(), speak_response=self.config.tts_enabled)
        if kind == "mode" and act_arg.strip().upper() == "MISSION":
            self.root.after(0, self.open_mission_control)
            return "Switched to 3D Spacecraft Mission Control mode."
        return ""

    def _capture_studio_frame(self, hands) -> None:
        if not hands:
            return
        with self._studio_lock:
            if self._capture_active and len(self._capture_samples) < self._capture_goal:
                feat = extract_landmark_features(hands[0])
                self._capture_samples.append(feat)
                if len(self._capture_samples) >= self._capture_goal:
                    self._capture_active = False
            if self._bio_capture_active and len(self._bio_capture_samples) < 15:
                self._bio_capture_samples.append(hands[0])
                if len(self._bio_capture_samples) >= 15:
                    self._bio_capture_active = False
            if self._glove_capture_active and len(self._glove_capture_samples) < 15:
                self._glove_capture_samples.append(hands[0])
                if len(self._glove_capture_samples) >= 15:
                    self._glove_capture_active = False

    def open_gesture_studio(self) -> None:
        """Open Personal ML Gesture Studio to record live poses and train the on-device classifier."""
        win = tk.Toplevel(self.root)
        win.title("JARVIS // Personal ML Gesture Studio")
        win.configure(bg=BG_DARK)
        win.geometry("560x540")
        win.transient(self.root)

        card = tk.Frame(win, bg=BG_PANEL, padx=16, pady=14)
        card.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        tk.Label(
            card,
            text="Train custom on-device 3D hand poses (KNN classifier, <1s training).",
            bg=BG_PANEL,
            fg=ACCENT,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 10))

        form = tk.Frame(card, bg=BG_PANEL)
        form.pack(fill=tk.X)

        var_name = tk.StringVar(value="SALUTE")
        var_type = tk.StringVar(value="command")
        var_arg = tk.StringVar(value="mission control")
        var_studio_status = tk.StringVar(value="Step 1: Click 'Record 30 Frames' while holding your pose.")

        tk.Label(form, text="Gesture Name", bg=BG_PANEL, fg=TEXT_MAIN, font=("Segoe UI", 9)).grid(row=0, column=0, sticky="w", pady=4)
        tk.Entry(form, textvariable=var_name, bg="#091321", fg=TEXT_MAIN, insertbackground=ACCENT, relief=tk.FLAT).grid(row=0, column=1, sticky="ew", pady=4, padx=(8, 0))

        tk.Label(form, text="Action Type", bg=BG_PANEL, fg=TEXT_MAIN, font=("Segoe UI", 9)).grid(row=1, column=0, sticky="w", pady=4)
        type_row = tk.Frame(form, bg=BG_PANEL)
        type_row.grid(row=1, column=1, sticky="w", pady=4, padx=(8, 0))
        for opt in ("command", "app", "hotkey", "mode"):
            tk.Radiobutton(
                type_row,
                text=opt,
                value=opt,
                variable=var_type,
                bg=BG_PANEL,
                fg=TEXT_MAIN,
                selectcolor="#091321",
                activebackground=BG_PANEL,
                font=("Segoe UI", 8),
            ).pack(side=tk.LEFT, padx=4)

        tk.Label(form, text="Action Target", bg=BG_PANEL, fg=TEXT_MAIN, font=("Segoe UI", 9)).grid(row=2, column=0, sticky="w", pady=4)
        tk.Entry(form, textvariable=var_arg, bg="#091321", fg=TEXT_MAIN, insertbackground=ACCENT, relief=tk.FLAT).grid(row=2, column=1, sticky="ew", pady=4, padx=(8, 0))
        form.columnconfigure(1, weight=1)

        tk.Label(
            card,
            textvariable=var_studio_status,
            bg="#091321",
            fg=TEXT_MAIN,
            font=("Consolas", 9),
            anchor="w",
            padx=8,
            pady=8,
        ).pack(fill=tk.X, pady=10)

        listbox = tk.Listbox(
            card,
            bg="#060c16",
            fg="#bfefff",
            selectbackground=ACCENT_ALT,
            selectforeground="#04101c",
            relief=tk.FLAT,
            font=("Consolas", 9),
            height=10,
        )
        listbox.pack(fill=tk.BOTH, expand=True, pady=(0, 10))
        studio_keys: List[str] = []

        def _refresh_list() -> None:
            listbox.delete(0, tk.END)
            studio_keys.clear()
            for gname, info in sorted(self.custom_classifier.gestures.items()):
                studio_keys.append(gname)
                scount = len(info.get("samples", []))
                listbox.insert(
                    tk.END,
                    f"{gname:<14} [{info.get('action_type', 'command')}] -> {info.get('action_arg', '')} ({scount} samples)",
                )

        def _poll_capture() -> None:
            if not win.winfo_exists():
                return
            with self._studio_lock:
                captured = len(self._capture_samples)
                goal = self._capture_goal
                active = self._capture_active
            if active:
                var_studio_status.set(f"Capturing pose: {captured} / {goal} frames...")
                win.after(80, _poll_capture)
            elif captured >= goal and goal > 0:
                var_studio_status.set(f"Captured {captured} frames! Click 'Train & Save Model'.")

        def _start_capture() -> None:
            if not self._camera_running:
                var_studio_status.set("Start Camera first to capture live hand landmarks.")
                return
            with self._studio_lock:
                self._capture_samples = []
                self._capture_goal = 30
                self._capture_active = True
            var_studio_status.set("Capturing pose: 0 / 30 frames... hold pose steady.")
            win.after(80, _poll_capture)

        def _train_and_save() -> None:
            gname = var_name.get().strip().upper()
            if not gname:
                messagebox.showwarning("Gesture Studio", "Please enter a gesture name.", parent=win)
                return
            with self._studio_lock:
                samples = list(self._capture_samples)
            if len(samples) < 5:
                messagebox.showwarning("Gesture Studio", "Record at least 5 frames first.", parent=win)
                return
            scount = self.custom_classifier.add_gesture_samples(
                gname,
                samples,
                action_type=var_type.get().strip() or "command",
                action_arg=var_arg.get().strip(),
            )
            classes = len(self.custom_classifier.gestures)
            var_studio_status.set(f"Saved & trained '{gname}' ({scount} samples, {classes} total classes).")
            self.log_message(f"Gesture Studio: Trained '{gname}' -> {var_type.get()}:{var_arg.get()} ({scount} samples).")
            _refresh_list()

        def _delete_selected() -> None:
            sel = listbox.curselection()
            if not sel:
                return
            key = studio_keys[sel[0]]
            self.custom_classifier.delete_gesture(key)
            var_studio_status.set(f"Deleted custom gesture '{key}'.")
            self.log_message(f"Gesture Studio: Deleted '{key}'.")
            _refresh_list()

        btn_row = tk.Frame(card, bg=BG_PANEL)
        btn_row.pack(fill=tk.X)
        self._make_btn(btn_row, "Record 30 Frames", _start_capture, accent=True).pack(side=tk.LEFT, padx=(0, 6))
        self._make_btn(btn_row, "Train & Save Model", _train_and_save).pack(side=tk.LEFT, padx=6)
        self._make_btn(btn_row, "Delete Selected", _delete_selected).pack(side=tk.LEFT, padx=6)
        self._make_btn(btn_row, "Close", win.destroy).pack(side=tk.RIGHT)
        _refresh_list()

    def open_voice_trainer_dialog(self) -> None:
        """Open Custom Voice & Hinglish Phrase Trainer + Voice Persona selector."""
        win = tk.Toplevel(self.root)
        win.title("JARVIS // Voice NLU & Persona Trainer")
        win.configure(bg=BG_DARK)
        win.geometry("620x520")
        win.transient(self.root)

        card = tk.Frame(win, bg=BG_PANEL, padx=16, pady=14)
        card.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        tk.Label(
            card,
            text="Teach JARVIS your personal Hindi/Hinglish phrases & pick Neural Voice persona.",
            bg=BG_PANEL,
            fg=ACCENT,
            font=("Segoe UI", 10, "bold"),
            anchor="w",
        ).pack(fill=tk.X, pady=(0, 8))

        # Voice Persona quick bar
        persona_row = tk.Frame(card, bg="#091321", padx=8, pady=6)
        persona_row.pack(fill=tk.X, pady=(0, 10))
        tk.Label(persona_row, text="Voice:", bg="#091321", fg=TEXT_MUTED, font=("Segoe UI", 8, "bold")).pack(side=tk.LEFT, padx=(0, 6))
        var_voice_info = tk.StringVar(value=f"Active Voice: {self.config.tts_neural_voice}")

        def _set_voice(v_id: str) -> None:
            self.config.tts_neural_voice = v_id
            self.voice.tts.neural_voice = v_id
            self.config.save()
            var_voice_info.set(f"Active Voice: {v_id} (Testing...)")
            self.voice.execute_command("hello", speak_response=True)

        for lbl, vid in (
            ("JARVIS UK", "en-GB-RyanNeural"),
            ("ChatGPT Warm", "en-US-GuyNeural"),
            ("Indian Clear", "en-IN-NeerjaNeural"),
            ("Hindi Madhur", "hi-IN-MadhurNeural"),
        ):
            self._make_btn(persona_row, lbl, lambda v=vid: _set_voice(v)).pack(side=tk.LEFT, padx=3)

        form = tk.Frame(card, bg=BG_PANEL)
        form.pack(fill=tk.X)
        var_phrase = tk.StringVar(value="kaam shuru karo")
        var_target = tk.StringVar(value="coding mode")

        tk.Label(form, text="When I say (English/Hinglish):", bg=BG_PANEL, fg=TEXT_MAIN, font=("Segoe UI", 9)).grid(row=0, column=0, sticky="w", pady=4)
        tk.Entry(form, textvariable=var_phrase, bg="#091321", fg=TEXT_MAIN, insertbackground=ACCENT, relief=tk.FLAT).grid(row=0, column=1, sticky="ew", pady=4, padx=(8, 0))
        tk.Label(form, text="Execute Action / Command:", bg=BG_PANEL, fg=TEXT_MAIN, font=("Segoe UI", 9)).grid(row=1, column=0, sticky="w", pady=4)
        tk.Entry(form, textvariable=var_target, bg="#091321", fg=TEXT_MAIN, insertbackground=ACCENT, relief=tk.FLAT).grid(row=1, column=1, sticky="ew", pady=4, padx=(8, 0))
        form.columnconfigure(1, weight=1)

        tk.Label(card, textvariable=var_voice_info, bg="#091321", fg=TEXT_MAIN, font=("Consolas", 9), anchor="w", padx=8, pady=6).pack(fill=tk.X, pady=8)

        lb = tk.Listbox(card, bg="#060c16", fg="#bfefff", selectbackground=ACCENT_ALT, selectforeground="#04101c", relief=tk.FLAT, font=("Consolas", 9), height=9)
        lb.pack(fill=tk.BOTH, expand=True, pady=(0, 8))
        rule_keys: List[str] = []

        def _refresh() -> None:
            lb.delete(0, tk.END)
            rule_keys.clear()
            for k, v in sorted(self.voice.trainer.rules.items()):
                rule_keys.append(k)
                lb.insert(tk.END, f"'{k}'  ==>  {v}")

        def _learn() -> None:
            p_txt = var_phrase.get().strip()
            t_txt = var_target.get().strip()
            if not p_txt or not t_txt:
                return
            msg = self.voice.trainer.train(p_txt, t_txt)
            var_voice_info.set(msg)
            self.log_message(f"Voice Trainer: {msg}")
            _refresh()

        def _delete() -> None:
            sel = lb.curselection()
            if not sel:
                return
            k = rule_keys[sel[0]]
            self.voice.trainer.delete(k)
            var_voice_info.set(f"Deleted rule '{k}'.")
            _refresh()

        def _test() -> None:
            p_txt = var_phrase.get().strip()
            if p_txt:
                self.voice.execute_command(p_txt, speak_response=True)

        brow = tk.Frame(card, bg=BG_PANEL)
        brow.pack(fill=tk.X)
        self._make_btn(brow, "Teach Phrase", _learn, accent=True).pack(side=tk.LEFT, padx=(0, 6))
        self._make_btn(brow, "Test Phrase", _test).pack(side=tk.LEFT, padx=6)
        self._make_btn(brow, "Delete Selected", _delete).pack(side=tk.LEFT, padx=6)
        self._make_btn(brow, "Close", win.destroy).pack(side=tk.RIGHT)
        _refresh()

    def _refresh_mode_buttons(self) -> None:
        active = self.engine.mode
        self.var_mode.set(active.value)
        for m, btn in self._mode_buttons.items():
            if m == active:
                btn.configure(bg=ACCENT, fg="#04101c")
            else:
                btn.configure(bg="#1a2f4a", fg=TEXT_MAIN)

    def toggle_keyboard_ui(self) -> None:
        visible = self.keyboard.toggle()
        self.engine.keyboard_visible = visible
        if visible:
            self.engine.set_mode(InteractionMode.KEYBOARD)
        elif self.engine.mode == InteractionMode.KEYBOARD:
            self.engine.set_mode(InteractionMode.MOUSE)
        self._refresh_mode_buttons()

    def _on_keyboard_closed(self) -> None:
        self.engine.keyboard_visible = False
        if self.engine.mode == InteractionMode.KEYBOARD:
            self.engine.set_mode(InteractionMode.MOUSE)
            self._refresh_mode_buttons()

    def _toggle_keyboard_from_thread(self) -> bool:
        ev = threading.Event()
        res = {"visible": self.keyboard.is_visible}

        def _do() -> None:
            self.toggle_keyboard_ui()
            res["visible"] = self.keyboard.is_visible
            ev.set()

        self.root.after(0, _do)
        ev.wait(timeout=1.0)
        return res["visible"]

    def _set_keyboard_from_thread(self, show: bool) -> None:
        def _do() -> None:
            if show:
                self.keyboard.show()
            else:
                self.keyboard.hide()
            self._refresh_mode_buttons()

        self.root.after(0, _do)

    def _hover_keyboard_from_thread(self, x: int, y: int) -> Optional[str]:
        self._ui_queue.put(("kb_hover", x, y))
        return None

    def _press_keyboard_from_thread(self, x: int, y: int) -> Optional[str]:
        ev = threading.Event()
        out = {"key": None}

        def _do() -> None:
            out["key"] = self.keyboard.press_at(x, y)
            ev.set()

        self.root.after(0, _do)
        ev.wait(timeout=0.5)
        return out["key"]

    def _pick_pdf_sync(self) -> Optional[Path]:
        ev = threading.Event()
        out: dict = {"path": None}

        def _do() -> None:
            picked = filedialog.askopenfilename(
                title="Select a PDF to summarize",
                filetypes=[("PDF Files", "*.pdf")],
            )
            if picked:
                out["path"] = Path(picked)
            ev.set()

        self.root.after(0, _do)
        ev.wait(timeout=30.0)
        return out["path"]

    def _pick_merge_folders_sync(self) -> Optional[tuple[Path, Path]]:
        ev = threading.Event()
        out: dict = {"pair": None}

        def _do() -> None:
            desktop = str(Path.home() / "Desktop")
            self.root.lift()
            self.root.attributes("-topmost", True)
            self.root.after(150, lambda: self.root.attributes("-topmost", False))
            src = filedialog.askdirectory(
                parent=self.root,
                initialdir=desktop,
                title="Step 1/2: Select SOURCE folder (will merge INTO Destination)",
            )
            if src:
                dst = filedialog.askdirectory(
                    parent=self.root,
                    initialdir=str(Path(src).parent),
                    title="Step 2/2: Select DESTINATION folder (final single merged folder)",
                )
                if dst:
                    out["pair"] = (Path(src), Path(dst))
            ev.set()

        self.root.after(0, _do)
        ev.wait(timeout=60.0)
        return out["pair"]

    def open_screenshots_folder(self) -> None:
        shots = Path(self.config.screenshots_dir)
        shots.mkdir(parents=True, exist_ok=True)
        try:
            import os

            os.startfile(str(shots))  # type: ignore[attr-defined]
        except Exception as exc:
            self.log_message(f"Screenshots folder: {shots} ({exc})")

    def _merge_folders_from_thread(self) -> str:
        if not self._merging_lock.acquire(blocking=False):
            return "Merge already in progress"

        def _worker() -> None:
            try:
                msg = self.engine.file_manager.merge_selected_or_picked(
                    move_items=self.config.merge_move_files,
                    picker_callback=self._pick_merge_folders_sync,
                )
                self.log_message(f"JARVIS: {msg}")
                if self.config.tts_enabled and not self.config.dry_run:
                    self.voice.tts.speak(msg)
            finally:
                self._merging_lock.release()

        threading.Thread(target=_worker, daemon=True).start()
        return "Merging folders..."

    def _run_quick(self, command: str) -> None:
        threading.Thread(
            target=lambda: self.voice.execute_command(command, speak_response=False),
            daemon=True,
        ).start()

    def submit_text_command(self) -> None:
        text = self.cmd_entry.get().strip()
        if not text:
            return
        self.cmd_entry.delete(0, tk.END)
        self.log_message(f"You: {text}")
        threading.Thread(
            target=lambda: self.voice.execute_command(text, speak_response=True),
            daemon=True,
        ).start()

    def summarize_pdf_dialog(self) -> None:
        picked = filedialog.askopenfilename(
            title="Select a PDF for JARVIS to summarize",
            filetypes=[("PDF Files", "*.pdf")],
        )
        if not picked:
            return
        self.log_message(f"Summarizing PDF: {Path(picked).name}...")

        def _worker() -> None:
            summary = self.ai.summarize_pdf(picked)
            self.log_message(f"JARVIS: {summary}")
            self.voice.tts.speak(summary)

        threading.Thread(target=_worker, daemon=True).start()

    def show_gesture_guide(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("JARVIS Gesture Reference")
        win.configure(bg=BG_DARK)
        win.geometry("620x500")
        txt = scrolledtext.ScrolledText(
            win,
            bg=BG_PANEL,
            fg=TEXT_MAIN,
            font=("Consolas", 10),
            relief=tk.FLAT,
            padx=12,
            pady=12,
        )
        txt.pack(fill=tk.BOTH, expand=True)
        txt.insert(tk.END, GESTURE_GUIDE)
        txt.configure(state=tk.DISABLED)

    def _apply_window_icon(self) -> None:
        ico = BUNDLE_DIR / "assets" / "jarvis_icon.ico"
        png = BUNDLE_DIR / "assets" / "jarvis_icon.png"
        try:
            if ico.exists():
                self.root.iconbitmap(str(ico))
            elif png.exists():
                img = ImageTk.PhotoImage(Image.open(png))
                self.root.iconphoto(True, img)
                self._icon_ref = img
        except Exception:
            pass

    def _init_tray_icon(self) -> None:
        if self.config.dry_run:
            return
        try:
            import pystray  # type: ignore

            png = BUNDLE_DIR / "assets" / "jarvis_icon.png"
            img = Image.open(png) if png.exists() else Image.new("RGB", (64, 64), (0, 229, 255))
            menu = pystray.Menu(
                pystray.MenuItem("Show JARVIS", lambda _i, _it: self._wake_ui_from_thread()),
                pystray.MenuItem("Toggle Camera", lambda _i, _it: self.root.after(0, self.toggle_camera)),
                pystray.MenuItem("Sleep JARVIS", lambda _i, _it: self.root.after(0, lambda: self.voice.handle_spoken_phrase("so jao"))),
                pystray.MenuItem("Exit", lambda _i, _it: self.root.after(0, self.on_close)),
            )
            self._tray_icon = pystray.Icon("GestureJARVIS", img, "GestureJARVIS", menu)
            threading.Thread(target=self._tray_icon.run, daemon=True).start()
        except Exception:
            self._tray_icon = None

    def open_settings_dialog(self) -> None:
        """Open in-app Settings modal for AI API keys, TTS voice, camera, and merge behavior."""
        win = tk.Toplevel(self.root)
        win.title("JARVIS Settings")
        win.configure(bg=BG_DARK)
        win.geometry("500x560")
        win.transient(self.root)
        win.grab_set()

        form = tk.Frame(win, bg=BG_PANEL, padx=16, pady=14)
        form.pack(fill=tk.BOTH, expand=True, padx=12, pady=12)

        fields: dict[str, tk.Variable] = {
            "ai_provider": tk.StringVar(value=self.config.ai_provider),
            "gemini_api_key": tk.StringVar(value=self.config.gemini_api_key),
            "gemini_model": tk.StringVar(value=self.config.gemini_model),
            "openai_api_key": tk.StringVar(value=self.config.openai_api_key),
            "openai_model": tk.StringVar(value=self.config.openai_model),
            "ollama_base_url": tk.StringVar(value=self.config.ollama_base_url),
            "ollama_model": tk.StringVar(value=self.config.ollama_model),
            "tts_engine": tk.StringVar(value=self.config.tts_engine),
            "tts_neural_voice": tk.StringVar(value=self.config.tts_neural_voice),
            "camera_index": tk.StringVar(value=str(self.config.camera_index)),
            "wake_word": tk.StringVar(value=self.config.wake_word),
            "critical_passphrase": tk.StringVar(value=self.config.critical_passphrase),
            "merge_move_files": tk.BooleanVar(value=self.config.merge_move_files),
        }

        specs = [
            ("AI Provider (auto/gemini/openai/ollama/offline)", "ai_provider", False),
            ("Gemini API Key", "gemini_api_key", True),
            ("Gemini Model", "gemini_model", False),
            ("OpenAI API Key", "openai_api_key", True),
            ("OpenAI Model", "openai_model", False),
            ("Ollama URL", "ollama_base_url", False),
            ("Ollama Model", "ollama_model", False),
            ("TTS Engine (auto/edge/winrt/pyttsx3)", "tts_engine", False),
            ("Neural Voice (en-GB-RyanNeural / en-US-GuyNeural)", "tts_neural_voice", False),
            ("Camera Index (0, 1, 2)", "camera_index", False),
            ("Wake Word", "wake_word", False),
            ("Safety Passphrase (optional)", "critical_passphrase", True),
        ]
        for row_idx, (label, key, masked) in enumerate(specs):
            tk.Label(form, text=label, bg=BG_PANEL, fg=TEXT_MAIN, font=("Segoe UI", 9), anchor="w").grid(
                row=row_idx, column=0, sticky="w", pady=4, padx=(0, 8)
            )
            tk.Entry(
                form,
                textvariable=fields[key],
                show="*" if masked else "",
                bg="#091321",
                fg=TEXT_MAIN,
                insertbackground=ACCENT,
                relief=tk.FLAT,
                width=28,
            ).grid(row=row_idx, column=1, sticky="ew", pady=4)
        form.columnconfigure(1, weight=1)

        tk.Checkbutton(
            form,
            text="Merge Folders moves items into 1 single folder",
            variable=fields["merge_move_files"],
            bg=BG_PANEL,
            fg=TEXT_MAIN,
            selectcolor="#091321",
            activebackground=BG_PANEL,
            font=("Segoe UI", 9),
        ).grid(row=len(specs), column=0, columnspan=2, sticky="w", pady=8)

        def _save_and_close() -> None:
            self.config.ai_provider = str(fields["ai_provider"].get()).strip() or "auto"
            self.config.gemini_api_key = str(fields["gemini_api_key"].get()).strip()
            self.config.gemini_model = str(fields["gemini_model"].get()).strip() or "gemini-2.0-flash"
            self.config.openai_api_key = str(fields["openai_api_key"].get()).strip()
            self.config.openai_model = str(fields["openai_model"].get()).strip() or "gpt-4o-mini"
            self.config.ollama_base_url = str(fields["ollama_base_url"].get()).strip() or "http://localhost:11434"
            self.config.ollama_model = str(fields["ollama_model"].get()).strip() or "llama3.2"
            self.config.tts_engine = str(fields["tts_engine"].get()).strip() or "auto"
            self.config.tts_neural_voice = str(fields["tts_neural_voice"].get()).strip() or "en-GB-RyanNeural"
            try:
                self.config.camera_index = max(0, int(str(fields["camera_index"].get()).strip()))
            except ValueError:
                pass
            self.config.wake_word = str(fields["wake_word"].get()).strip() or "jarvis"
            self.config.critical_passphrase = str(fields["critical_passphrase"].get()).strip()
            self.config.merge_move_files = bool(fields["merge_move_files"].get())

            self.voice.tts.engine_pref = self.config.tts_engine
            self.voice.tts.neural_voice = self.config.tts_neural_voice
            self.config.save()
            self.config.save_env_keys()
            self.log_message(f"Settings saved! Active AI backend: {self.ai.active_provider().upper()}.")
            win.destroy()

        btn_row = tk.Frame(form, bg=BG_PANEL)
        btn_row.grid(row=len(specs) + 1, column=0, columnspan=2, pady=(10, 0), sticky="e")
        self._make_btn(btn_row, "Cancel", win.destroy).pack(side=tk.LEFT, padx=6)
        self._make_btn(btn_row, "Save Settings", _save_and_close, accent=True).pack(side=tk.LEFT)

    def log_message(self, message: str) -> None:
        self._ui_queue.put(("log", message))

    def toggle_camera(self) -> None:
        if self._camera_running:
            self.stop_camera()
        else:
            self.start_camera()

    def start_camera(self) -> None:
        if self._camera_running:
            return
        self._stop_event.clear()
        self._camera_running = True
        self.btn_camera.configure(text="Stop Camera", bg="#ff5252", fg="#ffffff")
        self.var_status.set("INITIALIZING CAMERA...")
        self.log_message("Starting webcam and MediaPipe hand tracker...")
        if self.config.enable_mini_hud and not self.config.dry_run:
            self.mini_hud.show()
        self._camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self._camera_thread.start()

    def stop_camera(self) -> None:
        self._stop_event.set()
        self._camera_running = False
        self.engine.drag_drop.cancel()
        self.mini_hud.hide()
        self.btn_camera.configure(text="Start Camera", bg=ACCENT_ALT, fg="#04101c")
        self.var_status.set("CAMERA STOPPED")
        self._photo_ref = None
        self.video_label.configure(
            image="",
            text="Camera Feed Offline\nClick 'Start Camera' to begin gesture tracking",
        )

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        idx = self.config.camera_index
        for backend in (cv2.CAP_DSHOW, cv2.CAP_MSMF, cv2.CAP_ANY):
            cap = cv2.VideoCapture(idx, backend)
            if cap.isOpened():
                ok, _ = cap.read()
                if ok:
                    return cap
            cap.release()
        return None

    def _camera_loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        tracker: Optional[HandTracker] = None
        try:
            cap = self._open_capture()
            if cap is None:
                self.log_message("ERROR: Could not open webcam. Check camera connection/permissions.")
                self._ui_queue.put(("camera_failed",))
                return

            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera_width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera_height)
            cap.set(cv2.CAP_PROP_FPS, self.config.camera_fps)

            tracker = HandTracker(
                max_num_hands=self.config.max_num_hands,
                min_detection_confidence=self.config.min_detection_confidence,
                min_tracking_confidence=self.config.min_tracking_confidence,
                night_vision=self.config.night_vision_enabled,
                night_gamma=self.config.night_vision_gamma,
                airgap_mode=self.config.airgap_mode,
            )
            self._active_tracker = tracker
            self.log_message("Webcam & MediaPipe hand tracker started.")

            prev_t = time.monotonic()
            fps = 0.0
            while not self._stop_event.is_set():
                ok, frame = cap.read()
                if not ok or frame is None:
                    time.sleep(0.02)
                    continue

                if self.config.mirror_camera:
                    frame = cv2.flip(frame, 1)

                t_inf0 = time.perf_counter()
                hands = tracker.process(frame)
                infer_ms = (time.perf_counter() - t_inf0) * 1000.0
                self.blackbox.record_latency(infer_ms)
                self._capture_studio_frame(hands)
                if self._gesture_active:
                    res = self.engine.process_hands(hands)
                else:
                    res = GestureResult(mode=self.engine.mode, gesture_name="PAUSED")

                now_t = time.monotonic()
                dt = max(now_t - prev_t, 1e-4)
                prev_t = now_t
                fps = 0.85 * fps + 0.15 * (1.0 / dt)

                status = res.action_triggered or res.gesture_name
                if res.cursor_pos is not None and not res.action_triggered:
                    status = f"{res.gesture_name} ({res.cursor_pos[0]}, {res.cursor_pos[1]})"
                draw_hud_overlay(
                    frame,
                    hands,
                    frame_margin=self.config.frame_margin,
                    status_text=f"{status} | {infer_ms:.1f}ms",
                    mode_text=res.mode.value,
                    hold_progress=res.hold_progress,
                    fps=fps,
                    show_landmarks=self.config.show_hud_landmarks,
                    dragging=res.dragging,
                    effects=self._hud_effects,
                    gesture_name=res.gesture_name,
                    action_triggered=res.action_triggered,
                    night_vision=self.config.night_vision_enabled,
                )
                self._ui_queue.put(("frame", frame, res, infer_ms))
        except Exception as exc:
            self.log_message(f"Camera error: {exc}")
            self._ui_queue.put(("camera_failed",))
        finally:
            self._active_tracker = None
            if tracker is not None:
                tracker.close()
            if cap is not None:
                cap.release()
            self.engine.drag_drop.cancel()

    def _poll_ui_queue(self) -> None:
        latest_frame = None
        latest_result: Optional[GestureResult] = None
        latest_infer_ms = 0.0
        latest_mission_steer: Optional[tuple[float, float]] = None
        mission_zoom_delta = 0.0
        mission_reset = False

        while not self._ui_queue.empty():
            try:
                item = self._ui_queue.get_nowait()
            except queue.Empty:
                break
            kind = item[0]
            if kind == "log":
                self.log_box.configure(state=tk.NORMAL)
                self.log_box.insert(tk.END, f"{item[1]}\n")
                self.log_box.see(tk.END)
                self.log_box.configure(state=tk.DISABLED)
            elif kind == "frame":
                latest_frame = item[1]
                latest_result = item[2]
                latest_infer_ms = float(item[3]) if len(item) > 3 else 0.0
            elif kind == "mission_steer":
                latest_mission_steer = (float(item[1]), float(item[2]))
            elif kind == "mission_zoom":
                mission_zoom_delta += float(item[1])
            elif kind == "mission_reset":
                mission_reset = True
            elif kind == "kb_hover":
                self.keyboard.hit_test(item[1], item[2])
            elif kind == "camera_failed":
                self.stop_camera()

        if mission_reset:
            if not self.mission_hud.is_visible:
                self.mission_hud.show()
            self.mission_hud.reset_attitude()
        if abs(mission_zoom_delta) > 1e-4:
            if not self.mission_hud.is_visible:
                self.mission_hud.show()
            self.mission_hud.zoom_delta(mission_zoom_delta)
        if latest_mission_steer is not None:
            if not self.mission_hud.is_visible:
                self.mission_hud.show()
            self.mission_hud.steer_from_hand(*latest_mission_steer)

        if latest_frame is not None:
            rgb = cv2.cvtColor(latest_frame, cv2.COLOR_BGR2RGB)
            lw = max(self.video_label.winfo_width(), 640)
            lh = max(self.video_label.winfo_height(), 360)
            h, w = rgb.shape[:2]
            scale = min(lw / w, lh / h)
            nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
            resized = cv2.resize(rgb, (nw, nh), interpolation=cv2.INTER_AREA)
            img = Image.fromarray(resized)
            self._photo_ref = ImageTk.PhotoImage(image=img)
            self.video_label.configure(image=self._photo_ref, text="")

        if latest_result is not None:
            lat = f" | {latest_infer_ms:.1f}ms" if latest_infer_ms > 0 else ""
            tags: List[str] = []
            if self.config.airgap_mode:
                tags.append("AIRGAP")
            if self.config.night_vision_enabled:
                tags.append("NVG")
            if self.config.glove_mode:
                tags.append("GLOVE")
            if self.interlock.is_armed():
                tags.append("ARMED")
            tag_str = f" [{' '.join(tags)}]" if tags else ""
            self.var_status.set(f"{latest_result.mode.value} // {latest_result.gesture_name}{lat}{tag_str}")
            if self.mini_hud.is_visible:
                self.mini_hud.update_state(
                    latest_result.mode.value,
                    latest_result.action_triggered or latest_result.gesture_name,
                    latest_result.hold_progress,
                )
        if self.var_mode.get() != self.engine.mode.value:
            self._refresh_mode_buttons()

        self.root.after(20, self._poll_ui_queue)

    def _sync_voice_lang(self) -> None:
        self.config.voice_language = self.var_voice_lang.get()
        self.log_message(f"Voice recognition language set to: {self.config.voice_language}")

    def _wake_ui_from_thread(self) -> None:
        def _do() -> None:
            try:
                self.root.deiconify()
                self.root.lift()
                self.root.attributes("-topmost", True)
                self.root.after(150, lambda: self.root.attributes("-topmost", False))
            except Exception:
                pass

        self.root.after(0, _do)

    def _sleep_ui_from_thread(self) -> None:
        def _do() -> None:
            try:
                if self._tray_icon is not None:
                    self.root.withdraw()
                else:
                    self.root.iconify()
            except Exception:
                pass

        self.root.after(0, _do)

    def _close_app_from_thread(self) -> None:
        self.root.after(1400, self.on_close)

    def _animate_reactor(self) -> None:
        """Animate the JARVIS Arc Reactor core & voice/mic equalizer at ~30 FPS."""
        if not hasattr(self, "reactor_canvas") or not self.reactor_canvas.winfo_exists():
            return

        c = self.reactor_canvas
        w = max(c.winfo_width(), 380)
        h = 74
        cx, cy = 54, h // 2
        now = time.monotonic()

        speaking = self.voice.tts.is_speaking
        sleeping = self.voice.is_sleeping
        awake = self.voice.is_awake
        mic_lvl = self.voice.audio_level

        if speaking:
            speed = 9.0
            state_txt = "SPEAKING..."
            core_col = "#00ffaa"
            ring_col = "#00e5ff"
            energy = 0.55 + 0.45 * abs(math.sin(now * 14.0))
        elif sleeping:
            speed = 0.6
            state_txt = "SLEEPING (UTH JAO)"
            core_col = "#4a6fa5"
            ring_col = "#1a334d"
            energy = 0.08
        elif awake:
            speed = 6.5
            state_txt = "AWAKE // LISTENING"
            core_col = "#ffd54f"
            ring_col = "#00e5ff"
            energy = max(0.35, mic_lvl)
        elif self._camera_running:
            speed = 3.2
            state_txt = "GESTURE + VOICE ACTIVE"
            core_col = "#00e5ff"
            ring_col = "#00b8d4"
            energy = max(0.18, mic_lvl)
        else:
            speed = 1.6
            state_txt = "STANDBY"
            core_col = "#00b8d4"
            ring_col = "#1f5a82"
            energy = max(0.12, mic_lvl)

        self._reactor_angle = (self._reactor_angle + speed) % 360.0
        a1 = self._reactor_angle
        a2 = (-self._reactor_angle * 1.6) % 360.0

        c.delete("all")
        # Outer rotating segmented ring
        for off in (0, 120, 240):
            c.create_arc(cx - 28, cy - 28, cx + 28, cy + 28, start=a1 + off, extent=80, style=tk.ARC, outline=ring_col, width=3)
        # Inner counter-rotating ring
        for off in (0, 180):
            c.create_arc(cx - 19, cy - 19, cx + 19, cy + 19, start=a2 + off, extent=115, style=tk.ARC, outline=core_col, width=2)
        # Pulsing core
        r_core = 8 + int(4 * energy)
        c.create_oval(cx - r_core, cy - r_core, cx + r_core, cy + r_core, fill=core_col, outline="#ffffff", width=1)

        # Animated voice/audio equalizer bars
        bar_x0 = 104
        n_bars = 22
        bar_w = 5
        gap = 4
        for i in range(n_bars):
            wave = 0.5 + 0.5 * math.sin(now * (12.0 if speaking else 5.5) + i * 0.55)
            amp = max(4, int((4 + 24 * energy) * wave))
            bx = bar_x0 + i * (bar_w + gap)
            c.create_rectangle(bx, cy - amp, bx + bar_w, cy + amp, fill=core_col if i % 2 == 0 else ring_col, outline="")

        c.create_text(w - 14, cy, text=state_txt, anchor="e", fill=core_col, font=("Consolas", 9, "bold"))
        self.root.after(33, self._animate_reactor)

    def on_close(self) -> None:
        self.stop_camera()
        self.telemetry_bridge.stop()
        self.voice.shutdown()
        self.keyboard.hide()
        self.mini_hud.hide()
        self.mission_hud.hide()
        if self._tray_icon is not None:
            try:
                self._tray_icon.stop()
            except Exception:
                pass
        if not self._started_dry_run:
            self.config.save()
        self.root.destroy()

    def run(self) -> None:
        self.root.mainloop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GestureJARVIS Desktop Assistant")
    parser.add_argument("--dry-run", action="store_true", help="Simulate actions without controlling mouse/keyboard")
    parser.add_argument("--auto-camera", action="store_true", help="Start webcam immediately on launch")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = AppConfig.load()
    if args.dry_run:
        cfg.dry_run = True
    app = GestureJarvisApp(cfg)
    if args.auto_camera:
        app.root.after(200, app.start_camera)
    app.run()


if __name__ == "__main__":
    main()
