# GestureJARVIS — Presentation, Pitch & Demo Guide

Use this guide when presenting **GestureJARVIS** in hackathons, college vivas, or product demos.

---

## 1. 30-Second Elevator Pitch (Opening Speech)
> "Normally we interact with computers using physical keyboards and mice. I built **GestureJARVIS** — an AI-powered touchless Windows desktop assistant that combines real-time MediaPipe computer vision, bilingual Hindi and English voice control, and an agentic AI brain. You can control the cursor, drag and drop files, merge folders with two hands, type on a virtual keyboard, and talk to JARVIS naturally — even offline."

---

## 2. Live 3-Minute Demo Flow

### Setup Before Going Live
- Close unrelated apps, keep **2 test folders** (`DemoA`, `DemoB` with sample files) and **1 sample PDF** on the Desktop.
- Ensure good front lighting on your face/hands (avoid bright backlight behind you).
- Open `python main.py` (or `dist\GestureJARVIS\GestureJARVIS.exe`).

### Scene 1: Voice Wake & System Intelligence (40s)
1. Show the animated **Arc Reactor & Voice Equalizer** (`STANDBY`).
2. Say: **`"Uth jao Jarvis"`** (JARVIS activates continuously and glows gold-cyan).
3. Ask: **`"Battery kitni hai?"`** -> Speaks live CPU, RAM, and Battery percentage.
4. Say: **`"250 plus 150"`** or **`"YouTube pe Arijit Singh chalao"`**.

### Scene 2: Touchless Mouse, Drag & Drop, Animations (60s)
1. Click **Start Camera** -> Point with **Index finger (`☝️`)** to show the neon trail and targeting reticle moving the Windows cursor.
2. **Pinch & Hold (`0.42s`)** on a file -> drag it to another folder -> release to **Drop**.
3. Show **Victory Sign (`✌️`)** for `0.9s` -> white shutter flash + saved PNG -> click **`Open Shots`** to show it saved.
4. Show **Rock Sign (`🤘`)** -> non-focus-stealing **Virtual Keyboard** opens -> hover + pinch to type into Notepad.

### Scene 3: Signature Two-Hand Folder Merge & Reversible Organizer (40s)
1. Select `DemoA` and `DemoB` in File Explorer (or let the folder picker open).
2. Hold **both open palms apart** (`CLAP TO MERGE` energy beam appears) -> **bring hands together**.
3. Show **Organize Desk** (categorizes loose files safely while logging to `assets/audit_journal.json`) followed by **Rollback Org** to restore everything cleanly in 1 click.

### Scene 4: Aerospace Showstoppers — Gesture Studio & 3D Spacecraft Twin (45s)
1. Open **Gesture Studio** -> hold a custom pose for **30 frames** -> bind it to `"mission control"` -> click **Train & Save Model** (`<1s`).
2. Trigger your custom pose -> JARVIS switches to `MISSION` mode and opens the **3D Spacecraft Digital Twin**.
3. Rotate the wireframe CubeSat touchlessly with 1 hand, use **Two-Hand Pinch-to-Zoom** to zoom in/out on its solar arrays, show **Pinky Clutch** to lock the viewing angle, and hold **Open Palm (`0.5s`)** to reset attitude.

### Scene 5: Safety Passphrase & Sleep (20s)
1. Show how `Safety Passphrase` in Settings protects high-impact commands (`delete`, `lock screen`, `organize`).
2. Say: **`"So jao Jarvis"`** -> JARVIS replies and minimizes quietly while staying ready in the background.

---

## 3. Technical Interview / Viva Q&A

- **Q: How does pinch detection work at different distances from the webcam?**  
  **A:** In `hand_tracking.py` (`compute_hand_data`), distances between `THUMB_TIP` and `INDEX_TIP` are divided by `hand_scale` (Euclidean distance from `WRIST` to `MIDDLE_MCP`), making click and drag thresholds scale-invariant.

- **Q: How do you prevent accidental clicks or jitter while dragging files?**  
  **A:** `mouse_control.py` applies velocity-adaptive smoothing and a pixel deadzone, while `drag_drop.py` uses a 3-state machine (`IDLE -> PINCH_PENDING -> DRAGGING`) with pinch hysteresis (`0.30` start vs `0.40` release) and a `0.42s` hold / `14px` movement gate. Double-click also snaps Tap 2 back to Tap 1's pixel so Windows Explorer opens folders reliably.

- **Q: How does the Virtual Keyboard type without stealing focus from Notepad or Chrome?**  
  **A:** `virtual_keyboard.py` sets the Win32 `WS_EX_NOACTIVATE` extended window style and dispatches Unicode key events via `SendInput`.

- **Q: How does JARVIS work when cloud API keys hit rate limits or offline?**  
  **A:** `ai.py` cascades across **Gemini / OpenAI -> Local Ollama -> AST-safe math evaluator -> DuckDuckGo live web search -> offline extractive PDF summarization**.

- **Q: Why did you use Windows WinRT + WASAPI for audio?**  
  **A:** Legacy SAPI/pyttsx3 can fail on modern Windows 11 builds, and Bluetooth MME drivers can stall; `voice.py` prioritizes live WASAPI hardware mics via `sounddevice` and synthesizes speech via `edge-tts` or offline Windows WinRT `SpeechSynthesizer`.

- **Q: How does Personal ML Gesture Studio generalize without retraining a deep neural network?**  
  **A:** `custom_gestures.py` extracts a 68-dimensional wrist-relative, `hand_scale`-normalized 3D landmark + finger-state feature vector, trains an on-device distance-weighted `KNeighborsClassifier`, and enforces an open-set Euclidean centroid distance guard so everyday hand motion never triggers false positives.

- **Q: How does the 3D Spacecraft Digital Twin render cleanly with zero external 3D engine?**  
  **A:** `mission_hud.py` runs a pure-NumPy perspective rotation matrix (`Rx`/`Ry`/`Rz`) over a CubeSat wireframe geometry with solar wings and high-gain dish onto a live Tkinter Canvas, driven touchlessly by `InteractionMode.MISSION` and Two-Hand Pinch-to-Zoom (`Ctrl + Wheel` outside Mission mode).
