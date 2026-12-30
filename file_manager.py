"""File operation shortcuts (Copy, Paste, Delete, Undo, Redo) and active file detection."""

from __future__ import annotations

import ctypes
import json
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

from config import ASSETS_DIR
from mouse_control import MouseController


@dataclass
class MergeReport:
    """Summary of a folder merge operation."""

    source: Path
    target: Path
    files_merged: int = 0
    dirs_merged: int = 0
    conflicts_renamed: int = 0


def _unique_dest_path(dest: Path) -> Path:
    """Return a non-colliding file path like 'name (merged 1).ext' if dest exists."""
    if not dest.exists():
        return dest
    stem = dest.stem
    suffix = dest.suffix
    parent = dest.parent
    idx = 1
    while True:
        candidate = parent / f"{stem} (merged {idx}){suffix}"
        if not candidate.exists():
            return candidate
        idx += 1


class FileManager:
    """Executes clipboard/file management gestures and discovers selected files/folders on Windows."""

    def __init__(
        self,
        mouse: MouseController,
        confirm_delete: bool = False,
        confirm_callback: Optional[Callable[[], bool]] = None,
    ) -> None:
        self.mouse = mouse
        self.confirm_delete = confirm_delete
        self.confirm_callback = confirm_callback

    def copy(self) -> str:
        """Send Ctrl+C to copy selected text or files."""
        self.mouse.send_hotkey("ctrl", "c")
        return "Copied (Ctrl+C)"

    def paste(self) -> str:
        """Send Ctrl+V to paste clipboard contents."""
        self.mouse.send_hotkey("ctrl", "v")
        return "Pasted (Ctrl+V)"

    def undo(self) -> str:
        """Send Ctrl+Z to undo the last action."""
        self.mouse.send_hotkey("ctrl", "z")
        return "Undo (Ctrl+Z)"

    def redo(self) -> str:
        """Send Ctrl+Y to redo the last undone action."""
        self.mouse.send_hotkey("ctrl", "y")
        return "Redo (Ctrl+Y)"

    def delete_selected(self) -> str:
        """Delete currently selected file(s) using the Delete key (Recycle Bin on Windows)."""
        if self.confirm_delete and self.confirm_callback is not None:
            if not self.confirm_callback():
                return "Delete cancelled"
        self.mouse.press_key("delete")
        return "Deleted selected item"

    @staticmethod
    def get_clipboard_file_or_text() -> Optional[str]:
        """Read a file path (CF_HDROP or text path) from Windows clipboard if available."""
        if not sys.platform.startswith("win"):
            return None
        user32 = ctypes.windll.user32
        shell32 = ctypes.windll.shell32
        kernel32 = ctypes.windll.kernel32

        CF_UNICODETEXT = 13
        CF_HDROP = 15

        if not user32.OpenClipboard(None):
            return None
        try:
            if user32.IsClipboardFormatAvailable(CF_HDROP):
                handle = user32.GetClipboardData(CF_HDROP)
                if handle:
                    count = shell32.DragQueryFileW(handle, 0xFFFFFFFF, None, 0)
                    if count > 0:
                        buf = ctypes.create_unicode_buffer(1024)
                        shell32.DragQueryFileW(handle, 0, buf, len(buf))
                        return buf.value
            if user32.IsClipboardFormatAvailable(CF_UNICODETEXT):
                handle = user32.GetClipboardData(CF_UNICODETEXT)
                if handle:
                    ptr = kernel32.GlobalLock(handle)
                    if ptr:
                        try:
                            text = ctypes.wstring_at(ptr).strip().strip('"')
                            if text and Path(text).exists():
                                return text
                        finally:
                            kernel32.GlobalUnlock(handle)
        except Exception:
            return None
        finally:
            user32.CloseClipboard()
        return None

    @staticmethod
    def _get_explorer_selected_paths() -> List[Path]:
        """Return selected filesystem paths from open Windows Explorer windows."""
        if not sys.platform.startswith("win"):
            return []

        fg_hwnd = 0
        try:
            fg_hwnd = int(ctypes.windll.user32.GetForegroundWindow())
        except Exception:
            pass

        # 1. Try pywin32 COM
        try:
            import win32com.client  # type: ignore

            shell = win32com.client.Dispatch("Shell.Application")
            fallback: List[Path] = []
            for window in shell.Windows():
                try:
                    sel = window.Document.SelectedItems()
                    items = [Path(item.Path) for item in sel if Path(item.Path).exists()]
                    if items:
                        if fg_hwnd and int(getattr(window, "HWND", 0)) == fg_hwnd:
                            return items
                        if not fallback:
                            fallback = items
                except Exception:
                    continue
            if fallback:
                return fallback
        except Exception:
            pass

        # 2. PowerShell Shell.Application COM fallback (works without pywin32)
        ps_script = (
            "$sh = New-Object -ComObject Shell.Application; "
            "foreach ($w in $sh.Windows()) { "
            "  try { "
            "    $sel = $w.Document.SelectedItems(); "
            "    if ($sel.Count -gt 0) { "
            "      foreach ($it in $sel) { Write-Output $it.Path }; "
            "      break "
            "    } "
            "  } catch {} "
            "}"
        )
        try:
            res = subprocess.run(
                ["powershell", "-NoProfile", "-Command", ps_script],
                capture_output=True,
                text=True,
                timeout=3.0,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            if res.returncode == 0:
                paths = [Path(line.strip()) for line in res.stdout.splitlines() if line.strip()]
                return [p for p in paths if p.exists()]
        except Exception:
            pass

        return []

    @staticmethod
    def find_active_pdf() -> Optional[Path]:
        """Try clipboard or Windows Explorer selection for a PDF file."""
        clip = FileManager.get_clipboard_file_or_text()
        if clip:
            p = Path(clip)
            if p.is_file() and p.suffix.lower() == ".pdf":
                return p

        for p in FileManager._get_explorer_selected_paths():
            if p.is_file() and p.suffix.lower() == ".pdf":
                return p

        return None

    @staticmethod
    def find_selected_folders() -> List[Path]:
        """Return currently selected directories in Windows File Explorer."""
        return [p for p in FileManager._get_explorer_selected_paths() if p.is_dir()]

    @staticmethod
    def merge_folders(
        source_dir: str | Path,
        target_dir: str | Path,
        move_items: bool = False,
        conflict_policy: str = "rename",
    ) -> MergeReport:
        """Recursively merge contents of source_dir into target_dir safely."""
        src = Path(source_dir).resolve()
        dst = Path(target_dir).resolve()

        if not src.is_dir():
            raise ValueError(f"Source is not a directory: {src}")
        if not dst.is_dir():
            raise ValueError(f"Target is not a directory: {dst}")
        if src == dst:
            raise ValueError("Source and destination folders must be different.")
        if dst.is_relative_to(src):
            raise ValueError("Cannot merge a folder into one of its own subfolders.")

        report = MergeReport(source=src, target=dst)

        def _walk_merge(cur_src: Path, cur_dst: Path) -> None:
            for item in list(cur_src.iterdir()):
                dest_item = cur_dst / item.name
                if item.is_dir():
                    if not dest_item.exists():
                        dest_item.mkdir(parents=True, exist_ok=True)
                        report.dirs_merged += 1
                    elif not dest_item.is_dir():
                        dest_item = _unique_dest_path(dest_item)
                        dest_item.mkdir(parents=True, exist_ok=True)
                        report.dirs_merged += 1
                        report.conflicts_renamed += 1
                    else:
                        report.dirs_merged += 1
                    _walk_merge(item, dest_item)
                    if move_items:
                        try:
                            item.rmdir()
                        except OSError:
                            pass
                else:
                    final_dest = dest_item
                    if final_dest.exists():
                        if conflict_policy == "skip":
                            continue
                        if conflict_policy == "rename":
                            final_dest = _unique_dest_path(final_dest)
                            report.conflicts_renamed += 1
                    if move_items:
                        shutil.move(str(item), str(final_dest))
                    else:
                        shutil.copy2(str(item), str(final_dest))
                    report.files_merged += 1

        _walk_merge(src, dst)
        if move_items:
            try:
                src.rmdir()
            except OSError:
                pass
        return report

    def merge_selected_or_picked(
        self,
        move_items: bool = False,
        picker_callback: Optional[Callable[[], Optional[Tuple[Path, Path]]]] = None,
    ) -> str:
        """Merge two Explorer-selected folders, or fall back to picker_callback."""
        selected = self.find_selected_folders()
        pair: Optional[Tuple[Path, Path]] = None
        if len(selected) >= 2:
            pair = (selected[0], selected[1])
        elif picker_callback is not None:
            pair = picker_callback()

        if pair is None:
            return "Select 2 folders in Explorer (or pick them) to merge"

        src, dst = pair
        if self.mouse.dry_run:
            return f"[Dry-Run] Merge '{src.name}' -> '{dst.name}'"

        try:
            rep = self.merge_folders(src, dst, move_items=move_items)
        except Exception as exc:
            return f"Merge failed: {exc}"

        verb = "Moved" if move_items else "Merged"
        extra = f" ({rep.conflicts_renamed} renamed)" if rep.conflicts_renamed else ""
        return f"{verb} {rep.files_merged} files, {rep.dirs_merged} folders: '{src.name}' -> '{dst.name}'{extra}"

    @staticmethod
    def organize_folder(
        folder_path: str | Path,
        journal_path: Optional[Path] = None,
        dry_run: bool = False,
    ) -> str:
        """Safely categorize loose files in folder_path with a reversible audit journal."""
        target = Path(folder_path).resolve()
        if not target.is_dir():
            return f"Folder not found: {folder_path}"

        categories: Dict[str, tuple[str, ...]] = {
            "PDFs": (".pdf",),
            "Images": (".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp", ".svg"),
            "Documents": (".doc", ".docx", ".txt", ".md", ".csv", ".xlsx", ".pptx"),
            "Code": (".py", ".js", ".ts", ".html", ".css", ".json", ".cpp", ".java"),
            "Archives": (".zip", ".rar", ".7z", ".tar", ".gz"),
            "Media": (".mp3", ".wav", ".mp4", ".mkv", ".mov"),
        }

        ext_to_cat: Dict[str, str] = {}
        for cat, exts in categories.items():
            for ext in exts:
                ext_to_cat[ext] = cat

        moves: List[Dict[str, str]] = []
        for item in sorted(target.iterdir()):
            if not item.is_file():
                continue
            ext = item.suffix.lower()
            if ext in (".lnk", ".url", ".ini", ".exe", ".msi"):
                continue
            cat = ext_to_cat.get(ext)
            if cat is None:
                continue
            dest_dir = target / cat
            dest_file = _unique_dest_path(dest_dir / item.name)
            moves.append({"src": str(item), "dst": str(dest_file)})

        if not moves:
            return f"No loose files needed organizing in {target.name}."

        if dry_run:
            return f"[Dry-Run] Would organize {len(moves)} files in {target.name}"

        executed: List[Dict[str, str]] = []
        for mv in moves:
            src_p = Path(mv["src"])
            dst_p = Path(mv["dst"])
            dst_p.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src_p), str(dst_p))
            executed.append(mv)

        jpath = journal_path or (ASSETS_DIR / "audit_journal.json")
        jpath.parent.mkdir(parents=True, exist_ok=True)
        history: List[dict] = []
        if jpath.exists():
            try:
                history = json.loads(jpath.read_text(encoding="utf-8"))
            except Exception:
                history = []
        history.append({"timestamp": datetime.now().isoformat(), "folder": str(target), "moves": executed})
        jpath.write_text(json.dumps(history[-15:], indent=2), encoding="utf-8")
        return f"Organized {len(executed)} files in {target.name} (reversible via 'rollback organize')."

    @staticmethod
    def rollback_last_organize(journal_path: Optional[Path] = None) -> str:
        """Undo the most recent folder organization transaction from the audit journal."""
        jpath = journal_path or (ASSETS_DIR / "audit_journal.json")
        if not jpath.exists():
            return "No organize history found to roll back."
        try:
            history = json.loads(jpath.read_text(encoding="utf-8"))
        except Exception:
            return "Audit journal could not be read."
        if not history:
            return "No organize transactions left to roll back."

        last_tx = history.pop()
        restored = 0
        created_dirs = set()
        for mv in reversed(last_tx.get("moves", [])):
            src_p = Path(mv["src"])
            dst_p = Path(mv["dst"])
            if dst_p.exists():
                created_dirs.add(dst_p.parent)
                target_restore = _unique_dest_path(src_p)
                shutil.move(str(dst_p), str(target_restore))
                restored += 1
        for d in created_dirs:
            try:
                if d.is_dir() and not any(d.iterdir()):
                    d.rmdir()
            except OSError:
                pass
        jpath.write_text(json.dumps(history, indent=2), encoding="utf-8")
        return f"Rolled back {restored} files to their original locations."

