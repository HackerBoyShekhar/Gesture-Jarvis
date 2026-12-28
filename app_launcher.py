"""Application launcher, Windows system actions (Lock, Show Desktop, Alt+Tab), and media keys."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import webbrowser
from pathlib import Path
from typing import Dict, Optional

from mouse_control import MouseController


class AppLauncher:
    """Launches desktop applications/websites and executes Windows system/media controls."""

    COMMON_WINDOWS_PATHS: Dict[str, tuple[str, ...]] = {
        "chrome": (
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
        ),
        "vscode": (
            os.path.expandvars(r"%LOCALAPPDATA%\Programs\Microsoft VS Code\Code.exe"),
            r"C:\Program Files\Microsoft VS Code\Code.exe",
        ),
    }

    APP_ALIASES: Dict[str, str] = {
        "google chrome": "chrome",
        "browser": "chrome",
        "chrome": "chrome",
        "vs code": "vscode",
        "visual studio code": "vscode",
        "code": "vscode",
        "vscode": "vscode",
        "file explorer": "explorer",
        "files": "explorer",
        "explorer": "explorer",
        "calculator": "calculator",
        "calc": "calculator",
        "notepad": "notepad",
        "terminal": "wt",
        "cmd": "cmd",
        "command prompt": "cmd",
        "paint": "mspaint",
        "settings": "ms-settings:",
    }

    WEB_SHORTCUTS: Dict[str, str] = {
        "youtube": "https://www.youtube.com",
        "google": "https://www.google.com",
        "gmail": "https://mail.google.com",
        "github": "https://github.com",
        "chatgpt": "https://chat.openai.com",
    }

    def __init__(
        self,
        mouse: Optional[MouseController] = None,
        apps_map: Optional[Dict[str, str]] = None,
        dry_run: bool = False,
    ) -> None:
        self.mouse = mouse or MouseController(dry_run=dry_run)
        self.dry_run = dry_run
        self.apps_map = dict(apps_map or {
            "chrome": "chrome",
            "vscode": "code",
            "explorer": "explorer",
            "calculator": "calc",
            "notepad": "notepad",
        })

    def _resolve_executable(self, canonical_name: str) -> str:
        cmd = self.apps_map.get(canonical_name, canonical_name)
        found = shutil.which(cmd)
        if found:
            return found
        for candidate in self.COMMON_WINDOWS_PATHS.get(canonical_name, ()):
            if Path(candidate).exists():
                return candidate
        return cmd

    def open_app(self, app_name: str) -> str:
        """Open a desktop app or known web shortcut by friendly name."""
        key = app_name.strip().lower()
        if key in self.WEB_SHORTCUTS:
            url = self.WEB_SHORTCUTS[key]
            if not self.dry_run:
                webbrowser.open(url)
            return f"Opened {key.title()}"

        canonical = self.APP_ALIASES.get(key, key)
        if canonical.startswith("ms-settings:"):
            if not self.dry_run and sys.platform.startswith("win"):
                os.startfile(canonical)  # type: ignore[attr-defined]
            return "Opened Windows Settings"

        exe = self._resolve_executable(canonical)
        if self.dry_run:
            return f"[Dry-Run] Open {canonical} ({exe})"

        try:
            if sys.platform.startswith("win"):
                if canonical == "chrome" and not Path(exe).exists() and not shutil.which(exe):
                    # Fallback to default browser if Chrome path not found
                    webbrowser.open("https://www.google.com")
                    return "Opened default browser"
                subprocess.Popen(
                    [exe],
                    shell=(canonical in ("explorer", "calculator", "notepad", "cmd", "wt")),
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            else:
                subprocess.Popen([exe], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return f"Opened {canonical.title()}"
        except Exception as exc:
            return f"Could not open {app_name}: {exc}"

    def lock_screen(self) -> str:
        """Lock the Windows workstation."""
        if self.dry_run:
            return "[Dry-Run] Lock Screen"
        if sys.platform.startswith("win"):
            ctypes.windll.user32.LockWorkStation()
            return "Screen locked"
        return "Lock screen supported on Windows"

    def minimize_all_windows(self) -> str:
        """Show desktop / minimize all windows (Win + D)."""
        self.mouse.send_hotkey("win", "d")
        return "Minimized all windows"

    def task_switch(self) -> str:
        """Switch active application window (Alt + Tab)."""
        self.mouse.send_hotkey("alt", "tab")
        return "Switched task (Alt+Tab)"

    def play_pause(self) -> str:
        """Toggle media play/pause."""
        self.mouse.press_key("media_play_pause")
        return "Media Play/Pause"

    def next_track(self) -> str:
        """Skip to next media track."""
        self.mouse.press_key("media_next")
        return "Next Track"

    def previous_track(self) -> str:
        """Go to previous media track."""
        self.mouse.press_key("media_prev")
        return "Previous Track"
