"""Central configuration for GestureJARVIS."""

from __future__ import annotations

import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
MODELS_DIR = BASE_DIR / "models"
SCREENSHOTS_DIR = ASSETS_DIR / "screenshots"
SETTINGS_FILE = ASSETS_DIR / "settings.json"


@dataclass
class AppConfig:
    """Runtime configuration for gesture tracking, desktop control, voice, and AI."""

    # Camera & MediaPipe
    camera_index: int = 0
    camera_width: int = 960
    camera_height: int = 540
    camera_fps: int = 30
    mirror_camera: bool = True
    max_num_hands: int = 2
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.7

    # Cursor mapping & smoothing
    frame_margin: float = 0.14
    cursor_smoothing_min: float = 0.22
    cursor_smoothing_max: float = 0.65
    cursor_deadzone_px: float = 2.5

    # Pinch & Drag-and-Drop thresholds (normalized by hand scale)
    pinch_start_ratio: float = 0.30
    pinch_release_ratio: float = 0.40
    pinky_pinch_ratio: float = 0.34
    drag_hold_seconds: float = 0.42
    drag_move_threshold_px: float = 14.0
    double_click_window_seconds: float = 0.48

    # Hold durations & cooldowns (seconds)
    action_hold_seconds: float = 0.65
    screenshot_hold_seconds: float = 0.90
    lock_hold_seconds: float = 2.00
    gesture_cooldown_seconds: float = 1.15
    swipe_cooldown_seconds: float = 0.90
    scroll_sensitivity: int = 90

    # Swipe velocity thresholds (normalized frame units per ~0.2s window)
    swipe_min_dx: float = 0.16
    swipe_min_dy: float = 0.15
    swipe_max_off_axis: float = 0.10

    # Safety & UX toggles
    dry_run: bool = False
    enable_lock_gesture: bool = True
    confirm_delete: bool = False
    show_hud_landmarks: bool = True

    # Two-hand Merge Folders gesture
    enable_merge_gesture: bool = True
    merge_start_distance: float = 0.28
    merge_trigger_distance: float = 0.16
    merge_window_seconds: float = 0.90
    merge_cooldown_seconds: float = 2.50
    merge_move_files: bool = False

    # Voice & TTS
    voice_enabled: bool = True
    tts_enabled: bool = True
    wake_word: str = "jarvis"
    wake_window_seconds: float = 10.0
    voice_engine: str = "auto"  # "auto" | "google" | "whisper"
    voice_language: str = "en-IN"
    whisper_model: str = "base"

    # AI Assistant
    ai_provider: str = "auto"  # "auto" | "openai" | "gemini" | "ollama" | "offline"
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", ""))
    openai_model: str = field(default_factory=lambda: os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    gemini_api_key: str = field(default_factory=lambda: os.getenv("GEMINI_API_KEY", ""))
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.0-flash"))
    ollama_base_url: str = field(default_factory=lambda: os.getenv("OLLAMA_BASE_URL", "http://localhost:11434"))
    ollama_model: str = field(default_factory=lambda: os.getenv("OLLAMA_MODEL", "llama3.2"))

    # Paths
    screenshots_dir: str = str(SCREENSHOTS_DIR)

    # Known apps for App Launcher
    apps: Dict[str, str] = field(
        default_factory=lambda: {
            "chrome": "chrome",
            "vscode": "code",
            "explorer": "explorer",
            "calculator": "calc",
            "notepad": "notepad",
        }
    )

    def ensure_directories(self) -> None:
        """Ensure required asset, model, and screenshot directories exist."""
        ASSETS_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        Path(self.screenshots_dir).mkdir(parents=True, exist_ok=True)

    def save(self, path: Path = SETTINGS_FILE) -> None:
        """Persist non-secret user settings to JSON."""
        self.ensure_directories()
        data = asdict(self)
        # Never persist API keys or temporary dry_run mode across restarts
        data["openai_api_key"] = ""
        data["gemini_api_key"] = ""
        data["dry_run"] = False
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path = SETTINGS_FILE) -> "AppConfig":
        """Load configuration from settings.json if present, merged with env vars."""
        cfg = cls()
        cfg.ensure_directories()
        if path.exists():
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                for key, value in raw.items():
                    if key in ("openai_api_key", "gemini_api_key") and not value:
                        continue
                    if hasattr(cfg, key):
                        setattr(cfg, key, value)
            except (OSError, json.JSONDecodeError):
                pass
        return cfg
