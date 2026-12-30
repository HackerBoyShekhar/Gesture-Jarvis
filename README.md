# GestureJARVIS — AI Gesture & Voice Controlled Desktop Assistant

Control your Windows desktop hands-free using animated JARVIS HUD hand gestures, bilingual Hindi + English wake/sleep voice commands (`"Uth jao Jarvis"` / `"So jao"`), a non-focus-stealing Virtual Keyboard, and an agentic AI assistant (Gemini, OpenAI, Ollama, DuckDuckGo web search, and PDF summarization).

## Quick Start

1. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
2. **Configure AI & Voice**: Click **Settings** inside the app (or copy `.env.example` to `.env`) to add `GEMINI_API_KEY`, `OPENAI_API_KEY`, or configure local [Ollama](https://ollama.com).
3. **Run JARVIS**:
   ```powershell
   python main.py
   ```
   Use `--dry-run` to test gestures safely without moving the real cursor or pressing system hotkeys:
   ```powershell
   python main.py --dry-run
   ```
4. **Build Standalone Windows `.exe`** (optional):
   ```powershell
   .\build_exe.ps1
   ```

## Gesture Controls

### Mouse Mode (Default)
| Gesture | Action |
|---|---|
| Index finger up | Move cursor smoothly (One-Euro filter + neon trail + targeting reticle) |
| Thumb + Index pinch tap | Left Click (with Pinch-Freeze cursor lock) |
| Rapid double pinch | Double Click (auto-snaps to tap 1 pixel to open files/folders) |
| Thumb + Index pinch hold + move | Drag & Drop files/windows |
| Dwell Click toggle (`~0.95s`) | Hold cursor still to auto-click without pinching |
| Pinky finger only up | Mouse-Lift Clutch (pause cursor to reposition hand comfortably) |
| Index + Middle closed (hold 0.3s) | Right Click |
| Index + Middle move up/down | Scroll Up / Scroll Down |
| Index + Middle swipe Left / Right | Undo (`Ctrl+Z`) / Redo (`Ctrl+Y`) |
| Three fingers up (hold) | Copy (`Ctrl+C`) |
| Four fingers up (hold) | Paste (`Ctrl+V`) |
| Thumb + Pinky (hold) | Delete selected file (`Delete`) |
| Victory sign V (hold) | Save Screenshot to `assets/screenshots/` (with shutter flash) |
| Five fingers swipe Left | Task Switch (`Alt+Tab`) |
| Five fingers swipe Down (or hold) | Minimize All Windows (`Win+D`) |
| Rock sign (Index + Pinky hold) | Toggle Virtual Keyboard |
| Closed Fist (hold 2.0s) | Lock Screen |
| Two open palms brought together (`👏`) | Merge 2 selected/picked folders into one |

### Dedicated Modes (HUD Buttons, Voice, or Left-Hand Modifier)
- **VOLUME** *(Left hand: Thumb + Index)*: Right-hand Thumb–Index distance sets 0–100% Volume (with live arc gauge).
- **BRIGHTNESS** *(Left hand: 3 fingers)*: Right-hand height sets 0–100% Brightness (with live arc gauge).
- **MEDIA** *(Left hand: 2 fingers)*: Open palm = Play/Pause, Swipe Right = Next Song, Swipe Left = Previous Song.
- **APPS** *(Left hand: Rock sign)*: 1 finger = Chrome, 2 = VS Code, 3 = Explorer, 4 = Calculator, 5 = Notepad.
- **KEYBOARD**: Non-focus-stealing QWERTY overlay; hover with index finger and pinch to type.

## Bilingual Voice & Agentic AI Commands (English + Hindi/Hinglish)
- **Wake / Sleep / Exit:** `"Uth jao Jarvis"` / `"Wake up"` (activates continuous listening), `"So jao"` (sleeps & minimizes), `"Band ho jao"` / `"Close Jarvis"` (exits).
- **Apps & Folders:** `"Open Chrome"`, `"Open Downloads"`, `"Open this"`, `"Chrome kholo"`, `"Naya folder Project banao"`.
- **Web & Media:** `"YouTube pe Arijit Singh chalao"`, `"Google pe Python tutorial search karo"`, `"Play music"`, `"Next song"`.
- **System & Controls:** `"Volume up"`, `"Awaz badhao"`, `"Battery kitni hai"`, `"Take a screenshot"`, `"Merge folders"`, `"Type Hello World"`.
- **Workflow Macros:** `"Coding mode"`, `"Study mode"`, `"Meeting mode"`, `"Relax mode"`.
- **Screen Vision & AI & PDF:** `"What is on my screen?"`, `"Explain this error"`, `"Summarize this PDF"`, `"250 * 48"`, or ask any question (powered by Gemini / OpenAI / Ollama with live DuckDuckGo web search fallback).

See [DEMO_GUIDE.md](DEMO_GUIDE.md) for the stage pitch script and technical Q&A guide.
