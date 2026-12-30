"""Application launcher, Windows system actions (Lock, Show Desktop, Alt+Tab), and media keys."""

from __future__ import annotations

import ctypes
import os
import shutil
import subprocess
import sys
import urllib.parse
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
        "task manager": "taskmgr",
        "control panel": "control",
        "word": "winword",
        "excel": "excel",
        "powerpoint": "powerpnt",
        "spotify": "spotify",
    }

    WEB_SHORTCUTS: Dict[str, str] = {
        "youtube": "https://www.youtube.com",
        "google": "https://www.google.com",
        "gmail": "https://mail.google.com",
        "github": "https://github.com",
        "chatgpt": "https://chat.openai.com",
        "whatsapp": "https://web.whatsapp.com",
        "instagram": "https://www.instagram.com",
        "linkedin": "https://www.linkedin.com",
        "maps": "https://maps.google.com",
        "spotify web": "https://open.spotify.com",
        "netflix": "https://www.netflix.com",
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

    FOLDER_SHORTCUTS: Dict[str, Path] = {
        "desktop": Path.home() / "Desktop",
        "downloads": Path.home() / "Downloads",
        "documents": Path.home() / "Documents",
        "pictures": Path.home() / "Pictures",
        "music": Path.home() / "Music",
        "videos": Path.home() / "Videos",
        "screenshots": Path(__file__).resolve().parent / "assets" / "screenshots",
    }

    def open_app(self, app_name: str) -> str:
        """Open a desktop app, folder/file shortcut, path, or website by friendly name."""
        raw = app_name.strip().strip('"')
        key = raw.lower()
        # 1. Known web shortcuts
        if key in self.WEB_SHORTCUTS:
            url = self.WEB_SHORTCUTS[key]
            if not self.dry_run:
                webbrowser.open(url)
            return f"Opened {key.title()}"

        # 2. Known user folders (Desktop, Downloads, Documents, Screenshots, etc.)
        folder_target = self.FOLDER_SHORTCUTS.get(key)

        # 3. Known app aliases take precedence over arbitrary file lookups
        if folder_target is None and key not in self.APP_ALIASES and raw:
            try:
                p = Path(raw)
                if p.exists():
                    folder_target = p
            except OSError:
                pass
            if folder_target is None:
                for base in (Path.home() / "Desktop", Path.home() / "Downloads", Path.home() / "Documents"):
                    try:
                        cand = base / raw
                        if cand.exists():
                            folder_target = cand
                            break
                    except OSError:
                        continue

        if folder_target is not None:
            if self.dry_run:
                return f"[Dry-Run] Open {folder_target}"
            if sys.platform.startswith("win"):
                os.startfile(str(folder_target))  # type: ignore[attr-defined]
            return f"Opened {folder_target.name}"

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

    def search_google(self, query: str) -> str:
        """Open Google search results for query in default browser."""
        clean = query.strip()
        if not clean:
            return "Please tell me what to search for."
        url = f"https://www.google.com/search?q={urllib.parse.quote_plus(clean)}"
        if not self.dry_run:
            webbrowser.open(url)
        return f"Searching Google for {clean}."

    def play_youtube(self, query: str) -> str:
        """Search or play a video/song on YouTube in browser."""
        clean = query.strip()
        if not clean:
            return self.open_app("youtube")
        url = f"https://www.youtube.com/results?search_query={urllib.parse.quote_plus(clean)}"
        if not self.dry_run:
            try:
                from duckduckgo_search import DDGS  # type: ignore

                with DDGS() as ddgs:
                    vids = list(ddgs.videos(f"youtube {clean}", max_results=2))
                for v in vids:
                    cand = v.get("content") or v.get("url") or ""
                    if "youtube.com/watch" in cand or "youtu.be/" in cand:
                        url = cand
                        break
            except Exception:
                pass
            webbrowser.open(url)
        return f"Opening YouTube for {clean}."

    def create_folder(self, folder_name: str, parent: str = "Desktop") -> str:
        """Create a new folder on Desktop (or specified folder)."""
        clean = "".join(c for c in folder_name.strip() if c not in '<>:"/\\|?*').strip()
        if not clean:
            return "Please specify a valid folder name."
        base = self.FOLDER_SHORTCUTS.get(parent.lower(), Path.home() / "Desktop")
        target = base / clean
        if self.dry_run:
            return f"[Dry-Run] Create folder {target}"
        try:
            target.mkdir(parents=True, exist_ok=True)
            return f"Created folder {clean} on {base.name}."
        except Exception as exc:
            return f"Could not create folder {clean}: {exc}"

    def get_system_status(self) -> str:
        """Return live CPU, RAM, and battery summary using psutil."""
        try:
            import psutil  # type: ignore

            cpu = int(round(psutil.cpu_percent(interval=0.1)))
            ram = int(round(psutil.virtual_memory().percent))
            bat = psutil.sensors_battery()
            if bat is not None:
                plug = "charging" if bat.power_plugged else "on battery"
                return f"CPU is at {cpu} percent, RAM at {ram} percent, and battery is {int(bat.percent)} percent ({plug})."
            return f"CPU is at {cpu} percent and RAM usage is {ram} percent."
        except Exception as exc:
            return f"Could not read system status: {exc}"
