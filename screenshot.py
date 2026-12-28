"""Screenshot capture utility saving timestamped PNGs."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Optional

from PIL import ImageGrab


class ScreenshotManager:
    """Captures full-screen screenshots into the configured folder."""

    def __init__(self, output_dir: str | Path, dry_run: bool = False) -> None:
        self.output_dir = Path(output_dir)
        self.dry_run = dry_run
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.last_screenshot_path: Optional[Path] = None

    def capture(self, filename_prefix: str = "jarvis_shot") -> Path:
        """Capture the entire screen and save as a PNG file."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        target = self.output_dir / f"{filename_prefix}_{timestamp}.png"

        if not self.dry_run:
            img = ImageGrab.grab(all_screens=True)
            img.save(target, format="PNG")
        self.last_screenshot_path = target
        return target
