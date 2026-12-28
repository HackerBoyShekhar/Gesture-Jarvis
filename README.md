# GestureJARVIS — AI Gesture & Voice Controlled Desktop Assistant

Control your Windows desktop hands-free using webcam hand gestures, wake-word voice commands (`"Jarvis"`), an on-screen Virtual Keyboard, and integrated AI (OpenAI, Gemini, Ollama) with PDF summarization.

## Quick Start

1. **Install dependencies** (core tracking & UI already run on Python 3.11 + OpenCV + MediaPipe + Pillow + Tkinter; install optional extras for enhanced audio/brightness/voice):
   ```powershell
   pip install -r requirements.txt
   ```
2. **Optional AI setup**: Copy `.env.example` to `.env` and add `OPENAI_API_KEY`, `GEMINI_API_KEY`, or run [Ollama](https://ollama.com) locally.
3. **Run JARVIS**:
   ```powershell
   python main.py
   ```
   Use `--dry-run` to test gestures safely without moving the real cursor or pressing system hotkeys:
   ```powershell
   python main.py --dry-run
   ```

## Gesture Controls

### Mouse Mode (Default)
| Gesture | Action |
|---|---|
| Index finger up | Move cursor smoothly |
| Thumb + Index pinch tap | Left Click |
| Rapid double pinch | Double Click |
| Thumb + Index pinch hold + move | Drag & Drop files/windows |
| Index + Middle closed (hold 0.3s) | Right Click |
| Index + Middle move up/down | Scroll Up / Scroll Down |
| Index + Middle swipe Left / Right | Undo (`Ctrl+Z`) / Redo (`Ctrl+Y`) |
| Three fingers up (hold) | Copy (`Ctrl+C`) |
| Four fingers up (hold) | Paste (`Ctrl+V`) |
| Thumb + Pinky (hold) | Delete selected file (`Delete`) |
| Victory sign V (hold) | Save Screenshot to `assets/screenshots/` |
| Five fingers swipe Left | Task Switch (`Alt+Tab`) |
| Five fingers swipe Down (or hold) | Minimize All Windows (`Win+D`) |
| Rock sign (Index + Pinky hold) | Toggle Virtual Keyboard |
| Closed Fist (hold 2.0s) | Lock Screen |

### Dedicated Modes (HUD Buttons, Voice, or Left-Hand Modifier)
- **VOLUME** *(Left hand: Thumb + Index)*: Right-hand Thumb–Index distance sets 0–100% Volume.
- **BRIGHTNESS** *(Left hand: 3 fingers)*: Right-hand height sets 0–100% Brightness.
- **MEDIA** *(Left hand: 2 fingers)*: Open palm = Play/Pause, Swipe Right = Next Song, Swipe Left = Previous Song.
- **APPS** *(Left hand: Rock sign)*: 1 finger = Chrome, 2 = VS Code, 3 = Explorer, 4 = Calculator, 5 = Notepad.
- **KEYBOARD**: Non-focus-stealing QWERTY overlay; hover with index finger and pinch to type.

## Voice & AI Commands
Say `"Jarvis"` followed by any command (or type in the GUI console):
- `"Open Chrome"`, `"Open VS Code"`, `"Open File Explorer"`, `"Open Calculator"`, `"Open Notepad"`
- `"Volume up"`, `"Set volume to 40"`, `"Brightness down"`, `"Take a screenshot"`
- `"Play music"`, `"Pause"`, `"Next song"`, `"Previous song"`
- `"Show keyboard"`, `"Minimize all"`, `"Lock screen"`
- `"Summarize this PDF"` (reads selected/copied PDF or opens picker, summarizes, and speaks aloud)
