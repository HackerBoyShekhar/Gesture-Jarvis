"""GestureJARVIS Command Center GUI and main application loop."""

from __future__ import annotations

import argparse
import queue
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, scrolledtext
from typing import Optional

import cv2
import numpy as np
from PIL import Image, ImageTk

from ai import AIAssistant
from config import AppConfig
from gestures import GestureEngine, GestureResult, InteractionMode
from hand_tracking import HandTracker, draw_hud_overlay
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
    "• Closed Fist (Hold 2.0s) -> Lock Screen\n"
    "• Two Open Hands Together -> Merge 2 Selected Folders\n\n"
    "=== DEDICATED MODES (HUD / Voice / Left-Hand Modifier) ===\n"
    "• VOLUME Mode (Left Thumb+Index)  -> Pinch distance = Volume\n"
    "• BRIGHTNESS Mode (Left 3-Finger) -> Hand height = Brightness\n"
    "• MEDIA Mode (Left 2-Finger)      -> Palm=Play/Pause, Swipe=Next/Prev\n"
    "• APPS Mode (Left Rock Sign)      -> 1=Chrome, 2=VS Code, 3=Explorer, 4=Calc, 5=Notepad\n"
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

        self._ui_queue: queue.Queue[tuple] = queue.Queue()
        self._camera_running = False
        self._gesture_active = True
        self._merging_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._camera_thread: Optional[threading.Thread] = None
        self._photo_ref: Optional[ImageTk.PhotoImage] = None

        self.ai = AIAssistant(config)
        self.engine = GestureEngine(
            config=config,
            on_toggle_keyboard=self._toggle_keyboard_from_thread,
            on_keyboard_hover=self._hover_keyboard_from_thread,
            on_keyboard_press=self._press_keyboard_from_thread,
            on_merge_folders=self._merge_folders_from_thread,
            on_event=self.log_message,
        )
        self.keyboard = VirtualKeyboardWindow(
            parent=self.root,
            mouse=self.engine.mouse,
            on_close=self._on_keyboard_closed,
        )
        self.voice = VoiceAssistant(
            config=config,
            engine=self.engine,
            ai=self.ai,
            on_log=self.log_message,
            on_toggle_keyboard=self._set_keyboard_from_thread,
            on_pick_pdf=self._pick_pdf_sync,
        )

        # Tk variables
        self.var_dry_run = tk.BooleanVar(value=config.dry_run)
        self.var_lock_enabled = tk.BooleanVar(value=config.enable_lock_gesture)
        self.var_tts_enabled = tk.BooleanVar(value=config.tts_enabled)
        self.var_mirror = tk.BooleanVar(value=config.mirror_camera)
        self.var_landmarks = tk.BooleanVar(value=config.show_hud_landmarks)
        self.var_gesture_active = tk.BooleanVar(value=True)
        self.var_status = tk.StringVar(value="IDLE // Ready")
        self.var_mode = tk.StringVar(value=InteractionMode.MOUSE.value)

        self._build_ui()
        self._poll_ui_queue()

        self.log_message(f"JARVIS initialized (AI backend: {self.ai.active_provider().upper()}).")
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

        tk.Label(
            header,
            textvariable=self.var_status,
            bg=BG_PANEL,
            fg=TEXT_MAIN,
            font=("Consolas", 10),
            padx=16,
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

        self._make_check(cam_bar, "Gestures Active", self.var_gesture_active, self._sync_toggles).pack(side=tk.LEFT, padx=8)
        self._make_check(cam_bar, "Mirror", self.var_mirror, self._sync_toggles).pack(side=tk.LEFT, padx=6)
        self._make_check(cam_bar, "Landmarks", self.var_landmarks, self._sync_toggles).pack(side=tk.LEFT, padx=6)
        self._make_check(cam_bar, "Dry Run", self.var_dry_run, self._sync_toggles).pack(side=tk.LEFT, padx=6)
        self._make_check(cam_bar, "Fist Lock", self.var_lock_enabled, self._sync_toggles).pack(side=tk.LEFT, padx=6)
        self._make_check(cam_bar, "TTS", self.var_tts_enabled, self._sync_toggles).pack(side=tk.LEFT, padx=6)

        self._make_btn(cam_bar, "Gesture Guide", self.show_gesture_guide).pack(side=tk.RIGHT, padx=4)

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
            ("Test Voice", lambda: self.voice.execute_command("hello", speak_response=True)),
            ("Mute", lambda: self._run_quick("mute")),
        ]
        for idx, (label, fn) in enumerate(quick_items):
            b = self._make_btn(act_grid, label, fn)
            b.grid(row=idx // 3, column=idx % 3, padx=4, pady=3, sticky="ew")
            act_grid.columnconfigure(idx % 3, weight=1)

        # JARVIS AI & Voice Console Card
        ai_card = self._make_card(right_col, "JARVIS VOICE & AI ASSISTANT", expand=True)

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
        self._make_btn(input_row, "PDF", self.summarize_pdf_dialog).pack(side=tk.LEFT)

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
        self.config.mirror_camera = self.var_mirror.get()
        self.config.show_hud_landmarks = self.var_landmarks.get()
        self.config.dry_run = self.var_dry_run.get()
        self.config.enable_lock_gesture = self.var_lock_enabled.get()
        self.config.tts_enabled = self.var_tts_enabled.get()

        self.engine.mouse.dry_run = self.config.dry_run
        self.engine.volume.dry_run = self.config.dry_run
        self.engine.brightness.dry_run = self.config.dry_run
        self.engine.launcher.dry_run = self.config.dry_run
        self.engine.screenshot.dry_run = self.config.dry_run
        self.voice.tts.enabled = self.config.tts_enabled
        self.voice.tts.dry_run = self.config.dry_run

    def select_mode(self, mode: InteractionMode) -> None:
        self.engine.set_mode(mode)
        if mode == InteractionMode.KEYBOARD:
            self.keyboard.show()
            self.engine.keyboard_visible = True
        self._refresh_mode_buttons()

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
            src = filedialog.askdirectory(title="Select SOURCE folder to merge from")
            if src:
                dst = filedialog.askdirectory(title="Select DESTINATION folder to merge into")
                if dst:
                    out["pair"] = (Path(src), Path(dst))
            ev.set()

        self.root.after(0, _do)
        ev.wait(timeout=60.0)
        return out["pair"]

    def _merge_folders_from_thread(self) -> str:
        if not self._merging_lock.acquire(blocking=False):
            return "Merge already in progress"
        try:
            return self.engine.file_manager.merge_selected_or_picked(
                move_items=self.config.merge_move_files,
                picker_callback=self._pick_merge_folders_sync,
            )
        finally:
            self._merging_lock.release()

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
        self._camera_thread = threading.Thread(target=self._camera_loop, daemon=True)
        self._camera_thread.start()

    def stop_camera(self) -> None:
        self._stop_event.set()
        self._camera_running = False
        self.engine.drag_drop.cancel()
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
            )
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

                hands = tracker.process(frame)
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
                    status_text=status,
                    mode_text=res.mode.value,
                    hold_progress=res.hold_progress,
                    fps=fps,
                    show_landmarks=self.config.show_hud_landmarks,
                    dragging=res.dragging,
                )
                self._ui_queue.put(("frame", frame, res))
        except Exception as exc:
            self.log_message(f"Camera error: {exc}")
            self._ui_queue.put(("camera_failed",))
        finally:
            if tracker is not None:
                tracker.close()
            if cap is not None:
                cap.release()
            self.engine.drag_drop.cancel()

    def _poll_ui_queue(self) -> None:
        latest_frame = None
        latest_result: Optional[GestureResult] = None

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
            elif kind == "kb_hover":
                self.keyboard.hit_test(item[1], item[2])
            elif kind == "camera_failed":
                self.stop_camera()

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
            self.var_status.set(f"{latest_result.mode.value} // {latest_result.gesture_name}")
            if latest_result.mode != self.engine.mode:
                self._refresh_mode_buttons()

        self.root.after(20, self._poll_ui_queue)

    def on_close(self) -> None:
        self.stop_camera()
        self.voice.shutdown()
        self.keyboard.hide()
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
