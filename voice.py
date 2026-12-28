"""JARVIS voice recognition (wake-word + SpeechRecognition/Whisper), intent router, and TTS."""

from __future__ import annotations

import queue
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Callable, Optional

from ai import AIAssistant
from config import AppConfig
from file_manager import FileManager
from gestures import GestureEngine, InteractionMode


class TTSEngine:
    """Thread-safe asynchronous Text-to-Speech using WinRT OneCore (Windows), pyttsx3, or SAPI."""

    def __init__(
        self,
        enabled: bool = True,
        dry_run: bool = False,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.enabled = enabled
        self.dry_run = dry_run
        self.on_log = on_log
        self._queue: queue.Queue[Optional[str]] = queue.Queue()
        self._stop_event = threading.Event()
        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()

    def _log(self, msg: str) -> None:
        if self.on_log is not None:
            self.on_log(msg)

    def speak(self, text: str) -> None:
        if not self.enabled or self.dry_run or not text.strip():
            return
        self._queue.put(text.strip())

    def _speak_winrt_wav(self, text: str) -> bool:
        """Synthesize speech with Windows WinRT SpeechSynthesizer (Microsoft David/Mark) and play WAV."""
        import tempfile
        import winsound

        wav_path = ""
        try:
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                wav_path = tmp.name

            safe_text = text.replace("'", "''").replace("\n", " ")[:600]
            safe_path = wav_path.replace("'", "''")
            ps_cmd = (
                "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
                "[Windows.Media.SpeechSynthesis.SpeechSynthesizer,Windows.Media.SpeechSynthesis,ContentType=WindowsRuntime] | Out-Null; "
                "$synth = New-Object Windows.Media.SpeechSynthesis.SpeechSynthesizer; "
                "$voice = [Windows.Media.SpeechSynthesis.SpeechSynthesizer]::AllVoices | "
                "Where-Object { $_.DisplayName -match 'Mark|David' } | Select-Object -First 1; "
                "if ($voice) { $synth.Voice = $voice }; "
                f"$op = $synth.SynthesizeTextToStreamAsync('{safe_text}'); "
                "$asTask = ([System.WindowsRuntimeSystemExtensions].GetMethods() | "
                "Where-Object { $_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and "
                "$_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]; "
                "$task = $asTask.MakeGenericMethod([Windows.Media.SpeechSynthesis.SpeechSynthesisStream]).Invoke($null, @($op)); "
                "$stream = $task.GetAwaiter().GetResult(); "
                "$inStream = [System.IO.WindowsRuntimeStreamExtensions]::AsStreamForRead($stream); "
                f"$outStream = [System.IO.File]::Create('{safe_path}'); "
                "$inStream.CopyTo($outStream); "
                "$outStream.Dispose(); $inStream.Dispose(); $stream.Dispose(); $synth.Dispose()"
            )
            res = subprocess.run(
                ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_cmd],
                capture_output=True,
                text=True,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                timeout=20,
            )
            target = Path(wav_path)
            if res.returncode == 0 and target.exists() and target.stat().st_size > 44:
                winsound.PlaySound(wav_path, winsound.SND_FILENAME)
                return True
            if res.stderr.strip():
                self._log(f"TTS (WinRT) error: {res.stderr.strip()[:160]}")
        except Exception as exc:
            self._log(f"TTS (WinRT) error: {exc}")
        finally:
            if wav_path:
                Path(wav_path).unlink(missing_ok=True)
        return False

    def _worker(self) -> None:
        engine = None
        if not sys.platform.startswith("win"):
            try:
                import pyttsx3  # type: ignore

                engine = pyttsx3.init()
                engine.setProperty("rate", 175)
            except Exception:
                engine = None

        while not self._stop_event.is_set():
            try:
                text = self._queue.get(timeout=0.3)
            except queue.Empty:
                continue
            if text is None:
                break

            if sys.platform.startswith("win"):
                # WinRT OneCore works reliably on Windows 10/11 even when legacy SAPI/pyttsx3 fails
                if self._speak_winrt_wav(text):
                    continue
                # Fallback to System.Speech
                safe = text.replace("'", "''")[:500]
                ps_cmd = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    f"$s.Speak('{safe}')"
                )
                try:
                    res = subprocess.run(
                        ["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps_cmd],
                        capture_output=True,
                        text=True,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                        timeout=25,
                    )
                    if res.returncode == 0:
                        continue
                except Exception:
                    pass

            if engine is None:
                try:
                    import pyttsx3  # type: ignore

                    engine = pyttsx3.init()
                    engine.setProperty("rate", 175)
                except Exception as exc:
                    self._log(f"TTS unavailable: {exc}")
                    engine = None
                    continue

            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as exc:
                self._log(f"TTS playback error: {exc}")
                engine = None

    def stop(self) -> None:
        self._stop_event.set()
        self._queue.put(None)


class VoiceAssistant:
    """Wake-word ('Jarvis') voice + text command router integrated with GestureEngine & AI."""

    def __init__(
        self,
        config: AppConfig,
        engine: GestureEngine,
        ai: AIAssistant,
        on_log: Optional[Callable[[str], None]] = None,
        on_toggle_keyboard: Optional[Callable[[bool], None]] = None,
        on_pick_pdf: Optional[Callable[[], Optional[Path]]] = None,
    ) -> None:
        self.config = config
        self.engine = engine
        self.ai = ai
        self.on_log = on_log
        self.on_toggle_keyboard = on_toggle_keyboard
        self.on_pick_pdf = on_pick_pdf

        self.tts = TTSEngine(enabled=config.tts_enabled, dry_run=config.dry_run, on_log=on_log)
        self._awake_until: float = 0.0
        self._listening = False
        self._stop_event = threading.Event()
        self._listen_thread: Optional[threading.Thread] = None

    def _log(self, message: str) -> None:
        if self.on_log is not None:
            self.on_log(message)

    def start_listening(self) -> bool:
        """Start background microphone wake-word & command loop if SpeechRecognition is available."""
        if self._listening or not self.config.voice_enabled:
            return False
        try:
            import speech_recognition as sr  # type: ignore
        except Exception:
            self._log("SpeechRecognition not installed; voice mic disabled (text commands & TTS active).")
            return False

        self._stop_event.clear()
        self._listening = True
        self._listen_thread = threading.Thread(target=self._mic_loop, args=(sr,), daemon=True)
        self._listen_thread.start()
        self._log("JARVIS voice listener started. Say 'Jarvis' followed by a command.")
        return True

    def stop_listening(self) -> None:
        self._stop_event.set()
        self._listening = False

    def shutdown(self) -> None:
        self.stop_listening()
        self.tts.stop()

    def _open_microphone(self, sr):
        """Open PyAudio Microphone or fall back to sounddevice input stream."""
        try:
            mic = sr.Microphone()
            # Trigger PyAudio check immediately
            with mic:
                pass
            return mic
        except Exception:
            import sounddevice as sd  # type: ignore

            class _SDStream:
                def __init__(self, stream) -> None:
                    self._stream = stream

                def read(self, frames: int) -> bytes:
                    data, _ = self._stream.read(frames)
                    return bytes(data)

            def _probe_rate(idx: int, preferred_rate: int) -> Optional[int]:
                for sr_rate in (16000, preferred_rate, 48000, 44100):
                    try:
                        sd.check_input_settings(device=idx, channels=1, samplerate=int(sr_rate), dtype="int16")
                        return int(sr_rate)
                    except Exception:
                        continue
                return None

            def _pick_input_device() -> tuple[Optional[int], int]:
                """Prefer a live WASAPI real hardware mic over virtual or silent MME drivers."""
                try:
                    devices = sd.query_devices()
                    hostapis = sd.query_hostapis()
                    virtual_keywords = ("virtual", "audiorelay", "vb-cable", "stereo mix", "sound mapper")

                    candidates = []
                    for idx, dev in enumerate(devices):
                        if dev["max_input_channels"] <= 0:
                            continue
                        name_low = dev["name"].lower()
                        if any(k in name_low for k in virtual_keywords):
                            continue
                        api_name = hostapis[dev["hostapi"]]["name"] if dev["hostapi"] < len(hostapis) else ""
                        is_wasapi = "wasapi" in api_name.lower()
                        is_headset = "headset" in name_low
                        is_mic = "microphone" in name_low or "mic" in name_low
                        rate = _probe_rate(idx, int(dev.get("default_samplerate", 16000)))
                        if rate is not None:
                            score = (2 if is_wasapi else 0) + (2 if is_headset else (1 if is_mic else 0))
                            candidates.append((score, idx, rate, api_name))

                    if candidates:
                        candidates.sort(key=lambda item: item[0], reverse=True)
                        _, best_idx, best_rate, _ = candidates[0]
                        return best_idx, best_rate
                except Exception:
                    pass
                return None, 16000

            selected_device, selected_rate = _pick_input_device()
            selected_name = "default"
            selected_api = ""
            try:
                if selected_device is not None:
                    d_info = sd.query_devices(selected_device)
                    selected_name = d_info["name"]
                    apis = sd.query_hostapis()
                    if d_info["hostapi"] < len(apis):
                        selected_api = apis[d_info["hostapi"]]["name"]
            except Exception:
                pass
            self._log(f"Mic selected: {selected_name} [{selected_api}, {selected_rate}Hz]")

            class _SoundDeviceMic(sr.AudioSource):
                def __init__(
                    self,
                    sample_rate: int = selected_rate,
                    chunk: int = 1024,
                    device: Optional[int] = selected_device,
                ) -> None:
                    self.SAMPLE_RATE = sample_rate
                    self.SAMPLE_WIDTH = 2
                    self.CHUNK = chunk
                    self.device = device
                    self._sd_stream = None
                    self.stream = None

                def __enter__(self):
                    self._sd_stream = sd.RawInputStream(
                        samplerate=self.SAMPLE_RATE,
                        blocksize=self.CHUNK,
                        channels=1,
                        dtype="int16",
                        device=self.device,
                    )
                    self._sd_stream.start()
                    self.stream = _SDStream(self._sd_stream)
                    return self

                def __exit__(self, exc_type, exc_val, exc_tb) -> None:
                    if self._sd_stream is not None:
                        try:
                            self._sd_stream.stop()
                            self._sd_stream.close()
                        finally:
                            self._sd_stream = None
                            self.stream = None

            return _SoundDeviceMic()

    def _mic_loop(self, sr) -> None:
        recognizer = sr.Recognizer()
        recognizer.dynamic_energy_threshold = True
        try:
            mic = self._open_microphone(sr)
        except Exception as exc:
            self._log(f"Microphone unavailable: {exc}")
            self._listening = False
            return

        with mic as source:
            recognizer.pause_threshold = 0.6
            try:
                recognizer.adjust_for_ambient_noise(source, duration=0.5)
            except Exception:
                pass
            recognizer.energy_threshold = max(70.0, min(float(recognizer.energy_threshold), 220.0))

            while not self._stop_event.is_set():
                try:
                    audio = recognizer.listen(source, timeout=1.5, phrase_time_limit=7.0)
                except sr.WaitTimeoutError:
                    continue
                except Exception:
                    time.sleep(0.3)
                    continue

                text = self._transcribe(recognizer, audio)
                if not text:
                    continue
                self._log(f"Heard: {text}")
                self.handle_spoken_phrase(text)

    def _transcribe(self, recognizer, audio) -> str:
        # Optional faster-whisper local recognition
        if self.config.voice_engine == "whisper":
            try:
                import tempfile
                from faster_whisper import WhisperModel  # type: ignore

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(audio.get_wav_data())
                    wav_path = tmp.name
                model = WhisperModel(self.config.whisper_model, compute_type="int8")
                segments, _ = model.transcribe(wav_path)
                Path(wav_path).unlink(missing_ok=True)
                return " ".join(seg.text for seg in segments).strip()
            except Exception:
                pass

        try:
            lang = getattr(self.config, "voice_language", "en-IN") or "en-IN"
            return recognizer.recognize_google(audio, language=lang).strip()
        except Exception as exc:
            err_name = type(exc).__name__
            if err_name == "RequestError":
                self._log(f"Speech API error: {exc}")
            return ""

    def handle_spoken_phrase(self, raw_text: str) -> Optional[str]:
        """Require wake word unless recently awakened, then execute command."""
        now = time.monotonic()
        wake = self.config.wake_word.lower().strip()
        lower = raw_text.lower().strip()
        wake_variants = (wake, "jarves", "jarvish", "jarwiz") if wake == "jarvis" else (wake,)

        matched_wake = next((w for w in wake_variants if w in lower), None)
        if matched_wake is not None:
            self._awake_until = now + self.config.wake_window_seconds
            # Strip wake word prefix/mentions
            pattern = "|".join(re.escape(w) for w in wake_variants)
            cleaned = re.sub(rf"\b(?:{pattern})\b[,:\s]*", "", raw_text, flags=re.IGNORECASE).strip()
            if not cleaned:
                reply = "Yes, I am listening."
                self._log(f"JARVIS: {reply}")
                self.tts.speak(reply)
                return reply
            return self.execute_command(cleaned)

        if now <= self._awake_until:
            return self.execute_command(raw_text)

        self._log("Tip: Say 'Jarvis' first (e.g., 'Hello Jarvis' or 'Jarvis open chrome').")
        return None

    def execute_command(self, command: str, speak_response: bool = True) -> str:
        """Route a command (from voice or GUI text input) to desktop tools or AI."""
        cmd = command.strip()
        low = cmd.lower()
        response: Optional[str] = None

        # Quick local greetings & conversation (instant English/Hinglish reply without LLM latency)
        if low in ("jarvis", "hey jarvis", "hi jarvis", "hello jarvis", "are you there", "sun rahe ho", "suno"):
            response = "Yes, I am listening! How can I help you?"
        elif low in ("hello", "hi", "hey", "namaste", "hello bhai", "hi bro"):
            response = "Hello! Main Jarvis hoon. Aap mujhse Chrome kholne, screenshot lene, folder merge karne, ya koi bhi sawal puchh sakte hain."
        elif any(p in low for p in ("how are you", "kaise ho", "kya haal hai", "kya hal hai")):
            response = "I am doing great and all systems are online! How are you?"
        elif any(p in low for p in ("who are you", "what is your name", "kaun ho", "tumhara naam")):
            response = "I am Jarvis, your AI gesture and voice controlled desktop assistant."
        elif any(p in low for p in ("thank you", "thanks", "shukriya", "dhanyawad")):
            response = "You are welcome! Anything else I can do?"
        elif low in ("bye", "goodbye", "alvida"):
            response = "Goodbye! Say Jarvis whenever you need me."
        elif any(p in low for p in ("what time", "current time", "time kya hua", "kitne baje")):
            response = f"The time is {time.strftime('%I:%M %p')}."
        elif any(p in low for p in ("what is the date", "today date", "today's date", "date kya hai", "aaj kya date")):
            response = f"Today is {time.strftime('%A, %d %B %Y')}."
        elif "joke" in low or "chutkula" in low:
            response = "Why do programmers prefer dark mode? Because light attracts bugs!"
        elif low in ("help", "what can you do", "kya kar sakte ho"):
            response = "I can open apps, control volume and brightness, take screenshots, merge folders, summarize PDFs, and chat with you."

        # Mode switches
        elif "mouse mode" in low:
            self.engine.set_mode(InteractionMode.MOUSE)
            response = "Switched to Mouse mode."
        elif "volume mode" in low:
            self.engine.set_mode(InteractionMode.VOLUME)
            response = "Switched to Volume gesture mode."
        elif "brightness mode" in low:
            self.engine.set_mode(InteractionMode.BRIGHTNESS)
            response = "Switched to Brightness gesture mode."
        elif "media mode" in low:
            self.engine.set_mode(InteractionMode.MEDIA)
            response = "Switched to Media gesture mode."
        elif "app mode" in low or "apps mode" in low or "launcher mode" in low:
            self.engine.set_mode(InteractionMode.APPS)
            response = "Switched to App Launcher mode."

        # Virtual keyboard
        elif "show keyboard" in low or "open keyboard" in low or "virtual keyboard" in low:
            if self.on_toggle_keyboard:
                self.on_toggle_keyboard(True)
            self.engine.keyboard_visible = True
            self.engine.set_mode(InteractionMode.KEYBOARD)
            response = "Virtual keyboard opened."
        elif "hide keyboard" in low or "close keyboard" in low:
            if self.on_toggle_keyboard:
                self.on_toggle_keyboard(False)
            self.engine.keyboard_visible = False
            self.engine.set_mode(InteractionMode.MOUSE)
            response = "Virtual keyboard closed."

        # Open apps
        elif low.startswith("open ") or low.startswith("launch "):
            target = re.sub(r"^(open|launch)\s+", "", low).strip()
            response = self.engine.launcher.open_app(target)

        # Screenshot
        elif "screenshot" in low or "take a picture" in low:
            path = self.engine.screenshot.capture()
            response = f"Screenshot saved to {path.name}."

        # Clipboard & file actions
        elif low in ("copy", "copy that"):
            response = self.engine.file_manager.copy()
        elif low in ("paste", "paste it"):
            response = self.engine.file_manager.paste()
        elif low in ("undo", "undo that"):
            response = self.engine.file_manager.undo()
        elif low in ("redo", "redo that"):
            response = self.engine.file_manager.redo()
        elif "delete file" in low or low == "delete":
            response = self.engine.file_manager.delete_selected()
        elif "merge folder" in low or "merge folders" in low:
            if self.engine.on_merge_folders is not None:
                response = self.engine.on_merge_folders()
            else:
                response = self.engine.file_manager.merge_selected_or_picked(
                    move_items=self.config.merge_move_files
                )

        # System controls
        elif "lock screen" in low or "lock computer" in low or "lock pc" in low:
            response = self.engine.launcher.lock_screen()
        elif "minimize all" in low or "show desktop" in low:
            response = self.engine.launcher.minimize_all_windows()
        elif "switch window" in low or "task switch" in low or "alt tab" in low:
            response = self.engine.launcher.task_switch()

        # Media controls
        elif any(k in low for k in ("play music", "pause music", "play pause", "pause", "resume music")):
            response = self.engine.launcher.play_pause()
        elif "next song" in low or "next track" in low:
            response = self.engine.launcher.next_track()
        elif "previous song" in low or "previous track" in low:
            response = self.engine.launcher.previous_track()

        # Volume
        elif "mute" in low:
            response = self.engine.volume.mute_toggle()
        elif "volume up" in low or "increase volume" in low:
            val = self.engine.volume.change_volume(10)
            response = f"Volume set to {val} percent."
        elif "volume down" in low or "decrease volume" in low:
            val = self.engine.volume.change_volume(-10)
            response = f"Volume set to {val} percent."
        elif m := re.search(r"set volume(?:\s+to)?\s+(\d{1,3})", low):
            val = self.engine.volume.set_volume(int(m.group(1)))
            response = f"Volume set to {val} percent."

        # Brightness
        elif "brightness up" in low or "increase brightness" in low:
            val = self.engine.brightness.change_brightness(15)
            response = f"Brightness set to {val} percent."
        elif "brightness down" in low or "decrease brightness" in low:
            val = self.engine.brightness.change_brightness(-15)
            response = f"Brightness set to {val} percent."
        elif m := re.search(r"set brightness(?:\s+to)?\s+(\d{1,3})", low):
            val = self.engine.brightness.set_brightness(int(m.group(1)))
            response = f"Brightness set to {val} percent."

        # PDF Summarization
        elif "summarize" in low and "pdf" in low:
            pdf_path = self._resolve_pdf_from_command(cmd)
            if pdf_path is None:
                response = "Please select or copy a PDF file first, or specify its path."
            else:
                response = self.ai.summarize_pdf(pdf_path)

        # General AI query
        if response is None:
            response = self.ai.ask(cmd)

        self._log(f"JARVIS: {response}")
        if speak_response:
            self.tts.speak(response)
        return response

    def _resolve_pdf_from_command(self, cmd: str) -> Optional[Path]:
        # Check if command includes an explicit file path
        m = re.search(r"([A-Za-z]:\\[^\n\"']+\.pdf|\"[^\"]+\.pdf\")", cmd, flags=re.IGNORECASE)
        if m:
            candidate = Path(m.group(1).strip('"'))
            if candidate.is_file():
                return candidate

        active = FileManager.find_active_pdf()
        if active is not None:
            return active

        if self.on_pick_pdf is not None:
            return self.on_pick_pdf()
        return None
