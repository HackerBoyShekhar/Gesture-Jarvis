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
from voice_nlu import (
    VoiceTrainer,
    normalize_bilingual,
    pick_best_transcript,
    resolve_app_fuzzy,
    strip_hinglish_fillers,
)


def _prepare_tts_text(text: str) -> str:
    """Strip markdown syntax/URLs so neural TTS reads naturally."""
    s = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    s = re.sub(r"[`*_#>~]", " ", s)
    s = re.sub(r"https?://\S+", "", s)
    return re.sub(r"\s+", " ", s).strip()


class TTSEngine:
    """Thread-safe asynchronous Text-to-Speech using Edge Neural (cascaded), WinRT, or SAPI."""

    def __init__(
        self,
        enabled: bool = True,
        dry_run: bool = False,
        engine_pref: str = "auto",
        neural_voice: str = "en-GB-RyanNeural",
        airgap_mode: bool = False,
        on_log: Optional[Callable[[str], None]] = None,
    ) -> None:
        self.enabled = enabled
        self.dry_run = dry_run
        self.engine_pref = engine_pref
        self.neural_voice = neural_voice
        self.airgap_mode = airgap_mode
        self.on_log = on_log
        self.is_speaking: bool = False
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

    def _speak_edge_tts(self, text: str) -> bool:
        """Speak using Microsoft Edge Neural voices with automatic fallback cascade on 1006."""
        import asyncio
        import tempfile

        mp3_path = ""
        try:
            import edge_tts  # type: ignore
            import pygame  # type: ignore

            clean_text = _prepare_tts_text(text)[:650]
            if not clean_text:
                return False

            has_devanagari = any("\u0900" <= ch <= "\u097f" for ch in clean_text)
            if has_devanagari:
                voice_candidates = ["hi-IN-MadhurNeural", "hi-IN-SwaraNeural"]
            else:
                pref = (self.neural_voice or "en-GB-RyanNeural").strip()
                voice_candidates = []
                for v in (pref, "en-GB-RyanNeural", "en-US-GuyNeural", "en-IN-NeerjaNeural"):
                    if v and v not in voice_candidates:
                        voice_candidates.append(v)

            synthesized = False
            for v_name in voice_candidates:
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                    mp3_path = tmp.name
                try:
                    async def _gen(vn: str = v_name) -> None:
                        comm = edge_tts.Communicate(clean_text, voice=vn, rate="+6%")
                        await comm.save(mp3_path)

                    asyncio.run(_gen())
                    target = Path(mp3_path)
                    if target.exists() and target.stat().st_size >= 200:
                        synthesized = True
                        break
                except Exception:
                    Path(mp3_path).unlink(missing_ok=True)
                    mp3_path = ""

            if not synthesized or not mp3_path:
                return False

            if not pygame.mixer.get_init():
                pygame.mixer.init(frequency=24000, size=-16, channels=2, buffer=1024)
            pygame.mixer.music.load(mp3_path)
            pygame.mixer.music.play()
            while pygame.mixer.music.get_busy() and not self._stop_event.is_set():
                time.sleep(0.05)
            pygame.mixer.music.unload()
            return True
        except Exception:
            return False
        finally:
            if mp3_path:
                Path(mp3_path).unlink(missing_ok=True)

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

            if not self.airgap_mode and self.engine_pref in ("auto", "edge"):
                self.is_speaking = True
                try:
                    if self._speak_edge_tts(text):
                        continue
                finally:
                    self.is_speaking = False

            if sys.platform.startswith("win") and self.engine_pref in ("auto", "winrt", "edge"):
                # WinRT OneCore works reliably on Windows 10/11 even when legacy SAPI/pyttsx3 fails
                self.is_speaking = True
                try:
                    if self._speak_winrt_wav(text):
                        continue
                finally:
                    self.is_speaking = False
                # Fallback to System.Speech
                safe = text.replace("'", "''")[:500]
                ps_cmd = (
                    "Add-Type -AssemblyName System.Speech; "
                    "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                    f"$s.Speak('{safe}')"
                )
                self.is_speaking = True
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
                finally:
                    self.is_speaking = False

            if engine is None:
                try:
                    import pyttsx3  # type: ignore

                    engine = pyttsx3.init()
                    engine.setProperty("rate", 175)
                except Exception as exc:
                    self._log(f"TTS unavailable: {exc}")
                    engine = None
                    continue

            self.is_speaking = True
            try:
                engine.say(text)
                engine.runAndWait()
            except Exception as exc:
                self._log(f"TTS playback error: {exc}")
                engine = None
            finally:
                self.is_speaking = False

    def stop(self) -> None:
        self._stop_event.set()
        self._queue.put(None)


class VoiceAssistant:
    """Bilingual (English + Hindi/Hinglish) Wake/Sleep voice & agentic command router."""

    def __init__(
        self,
        config: AppConfig,
        engine: GestureEngine,
        ai: AIAssistant,
        on_log: Optional[Callable[[str], None]] = None,
        on_toggle_keyboard: Optional[Callable[[bool], None]] = None,
        on_pick_pdf: Optional[Callable[[], Optional[Path]]] = None,
        on_wake_ui: Optional[Callable[[], None]] = None,
        on_sleep_ui: Optional[Callable[[], None]] = None,
        on_close_app: Optional[Callable[[], None]] = None,
        on_open_mission: Optional[Callable[[], None]] = None,
        interlock: Optional[object] = None,
        blackbox: Optional[object] = None,
        on_mission_command: Optional[Callable[[str], str]] = None,
    ) -> None:
        self.config = config
        self.engine = engine
        self.ai = ai
        self.on_log = on_log
        self.on_toggle_keyboard = on_toggle_keyboard
        self.on_pick_pdf = on_pick_pdf
        self.on_wake_ui = on_wake_ui
        self.on_sleep_ui = on_sleep_ui
        self.on_close_app = on_close_app
        self.on_open_mission = on_open_mission
        self.interlock = interlock
        self.blackbox = blackbox
        self.on_mission_command = on_mission_command
        self.trainer = VoiceTrainer()

        self.tts = TTSEngine(
            enabled=config.tts_enabled,
            dry_run=config.dry_run,
            engine_pref=getattr(config, "tts_engine", "auto"),
            neural_voice=getattr(config, "tts_neural_voice", "en-GB-RyanNeural"),
            airgap_mode=bool(getattr(config, "airgap_mode", False)),
            on_log=on_log,
        )
        self._awake_until: float = 0.0
        self._always_awake: bool = False
        self._sleeping: bool = False
        self.audio_level: float = 0.0
        self._listening = False
        self._stop_event = threading.Event()
        self._listen_thread: Optional[threading.Thread] = None

    @property
    def is_awake(self) -> bool:
        return not self._sleeping and (self._always_awake or time.monotonic() <= self._awake_until)

    @property
    def is_sleeping(self) -> bool:
        return self._sleeping

    def _log(self, message: str) -> None:
        if self.on_log is not None:
            self.on_log(message)

    def start_listening(self) -> bool:
        """Start background microphone wake-word & command loop if SpeechRecognition is available."""
        if self._listening:
            return False
        if not self.config.voice_enabled:
            self._log("Voice mic disabled (enable 'Voice Mic' checkbox to listen).")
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

            import numpy as np

            parent_voice = self

            class _SDStream:
                def __init__(self, stream) -> None:
                    self._stream = stream

                def read(self, frames: int) -> bytes:
                    data, _ = self._stream.read(frames)
                    raw = bytes(data)
                    try:
                        samples = np.frombuffer(raw, dtype=np.int16)
                        if samples.size:
                            peak = float(np.max(np.abs(samples))) / 8000.0
                            parent_voice.audio_level = min(1.0, 0.65 * parent_voice.audio_level + 0.35 * peak)
                    except Exception:
                        pass
                    return raw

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
            recognizer.pause_threshold = 0.55
            try:
                recognizer.adjust_for_ambient_noise(source, duration=0.4)
            except Exception:
                pass
            recognizer.energy_threshold = max(55.0, min(float(recognizer.energy_threshold), 190.0))

            while not self._stop_event.is_set():
                try:
                    audio = recognizer.listen(source, timeout=1.5, phrase_time_limit=8.0)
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
        airgap = bool(getattr(self.config, "airgap_mode", False))
        engine_pref = (getattr(self.config, "voice_engine", "auto") or "auto").lower()

        # 1. Local faster-whisper (works completely offline & in Air-Gap mode)
        if engine_pref == "whisper" or airgap:
            try:
                import tempfile
                from faster_whisper import WhisperModel  # type: ignore

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                    tmp.write(audio.get_wav_data())
                    wav_path = tmp.name
                model = getattr(self, "_whisper_model", None)
                if model is None:
                    model = WhisperModel(self.config.whisper_model, compute_type="int8")
                    self._whisper_model = model
                segments, _ = model.transcribe(wav_path)
                Path(wav_path).unlink(missing_ok=True)
                txt = " ".join(seg.text for seg in segments).strip()
                if txt:
                    return txt
            except Exception:
                pass

        # 2. Local Vosk recognizer if installed + local model present
        if engine_pref in ("vosk", "offline") or airgap:
            try:
                from vosk import KaldiRecognizer, Model  # type: ignore
                from config import MODELS_DIR

                vosk_dir = MODELS_DIR / "vosk"
                if vosk_dir.is_dir():
                    vmodel = getattr(self, "_vosk_model", None)
                    if vmodel is None:
                        vmodel = Model(str(vosk_dir))
                        self._vosk_model = vmodel
                    rec = KaldiRecognizer(vmodel, 16000)
                    rec.AcceptWaveform(audio.get_raw_data(convert_rate=16000, convert_width=2))
                    import json as _json

                    txt = str(_json.loads(rec.FinalResult()).get("text", "")).strip()
                    if txt:
                        return txt
            except Exception:
                pass

        if airgap:
            if not getattr(self, "_airgap_stt_warned", False):
                self._airgap_stt_warned = True
                self._log(
                    "Air-Gap Mode active: Cloud Google Speech blocked. Use typed console or install local faster-whisper/vosk."
                )
            return ""

        lang_pref = (getattr(self.config, "voice_language", "auto") or "auto").strip()
        langs = ("en-IN", "hi-IN") if lang_pref.lower() == "auto" else (lang_pref,)
        if len(langs) == 1:
            try:
                return recognizer.recognize_google(audio, language=langs[0]).strip()
            except Exception as exc:
                if type(exc).__name__ == "RequestError":
                    self._log(f"Speech API error: {exc}")
                return ""

        from concurrent.futures import ThreadPoolExecutor

        def _recognize_one(lang_code: str) -> List[Tuple[str, float]]:
            out: List[Tuple[str, float]] = []
            try:
                raw = recognizer.recognize_google(audio, language=lang_code, show_all=True)
                if isinstance(raw, dict) and isinstance(raw.get("alternative"), list):
                    for alt in raw["alternative"][:3]:
                        txt = str(alt.get("transcript", "")).strip()
                        conf = float(alt.get("confidence", 0.68))
                        if txt:
                            out.append((txt, conf))
                elif isinstance(raw, str) and raw.strip():
                    out.append((raw.strip(), 0.72))
            except Exception as exc:
                if type(exc).__name__ == "RequestError":
                    self._log(f"Speech API error: {exc}")
            return out

        candidates: List[Tuple[str, float]] = []
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(_recognize_one, lc) for lc in langs]
            for fut in futs:
                try:
                    candidates.extend(fut.result(timeout=8.0))
                except Exception:
                    pass
        return pick_best_transcript(candidates)

    @staticmethod
    def _is_wake_command(low: str) -> bool:
        wake_phrases = (
            "uth jao", "uth ja", "utho", "jaag jao", "jag jao",
            "wake up", "start jarvis", "arise jarvis",
        )
        return any(p in low for p in wake_phrases)

    @staticmethod
    def _is_sleep_command(low: str) -> bool:
        sleep_phrases = (
            "so jao", "so ja", "go to sleep", "sleep jarvis",
            "sleep mode", "go sleep",
        )
        return any(p in low for p in sleep_phrases)

    @staticmethod
    def _is_exit_command(low: str) -> bool:
        exit_phrases = (
            "band ho jao", "close jarvis", "exit jarvis",
            "shut down jarvis", "shutdown jarvis", "jarvis band karo",
        )
        return any(p in low for p in exit_phrases)

    def handle_spoken_phrase(self, raw_text: str) -> Optional[str]:
        """Handle bilingual wake ('uth jao jarvis'), sleep ('so jao'), and command routing."""
        now = time.monotonic()
        wake = self.config.wake_word.lower().strip()
        norm = normalize_bilingual(raw_text)
        lower = norm.lower().strip()
        wake_variants = (wake, "jarves", "jarvish", "jarwiz", "service") if wake == "jarvis" else (wake,)

        # Explicit "Uth jao Jarvis" / "Wake up" -> persistent awake mode + restore UI
        if self._is_wake_command(lower):
            return self.execute_command(norm)

        # Explicit "So jao" / "Go to sleep" -> sleep & minimize UI
        if self._is_sleep_command(lower) and (not self._sleeping or any(w in lower for w in wake_variants)):
            return self.execute_command(norm)

        # Explicit "Band ho jao" / "Close Jarvis"
        if self._is_exit_command(lower):
            return self.execute_command(norm)

        matched_wake = next((w for w in wake_variants if re.search(rf"\b{re.escape(w)}\b", lower)), None)
        if matched_wake is not None:
            self._sleeping = False
            self._awake_until = now + self.config.wake_window_seconds
            pattern = "|".join(re.escape(w) for w in wake_variants)
            cleaned = re.sub(rf"\b(?:{pattern})\b[,:\s]*", "", norm, flags=re.IGNORECASE).strip()
            if not cleaned:
                reply = "Yes, I am listening!"
                self._log(f"JARVIS: {reply}")
                self.tts.speak(reply)
                return reply
            return self.execute_command(cleaned)

        if not self._sleeping and (self._always_awake or now <= self._awake_until):
            return self.execute_command(norm)

        if self._sleeping:
            self._log("Sleeping... Say 'Uth jao Jarvis' to wake me up.")
        else:
            self._log("Tip: Say 'Uth jao Jarvis' (for continuous chat) or 'Jarvis <command>'.")
        return None

    def _run_agent_tool(self, action: str, arg: str) -> Optional[str]:
        """Execute a structured tool action requested by the AI agent planner."""
        act = action.lower().strip()
        if act == "open_app":
            return self.engine.launcher.open_app(arg)
        if act == "web_search":
            return self.engine.launcher.search_google(arg)
        if act == "youtube_play":
            return self.engine.launcher.play_youtube(arg)
        if act == "create_folder":
            return self.engine.launcher.create_folder(arg)
        if act == "set_volume":
            nums = re.findall(r"\d+", arg)
            return f"Volume set to {self.engine.volume.set_volume(int(nums[0]))} percent." if nums else None
        if act == "set_brightness":
            nums = re.findall(r"\d+", arg)
            return f"Brightness set to {self.engine.brightness.set_brightness(int(nums[0]))} percent." if nums else None
        if act == "screenshot":
            return f"Screenshot saved to {self.engine.screenshot.capture().name}."
        if act == "merge_folders":
            if self.engine.on_merge_folders is not None:
                return self.engine.on_merge_folders()
            return self.engine.file_manager.merge_selected_or_picked(move_items=self.config.merge_move_files)
        if act == "type_text":
            self.engine.mouse.type_text(arg)
            return f"Typed: {arg}"
        if act == "system_status":
            return self.engine.launcher.get_system_status()
        if act == "lock_screen":
            return self.engine.launcher.lock_screen()
        if act == "minimize_all":
            return self.engine.launcher.minimize_all_windows()
        if act == "play_pause":
            return self.engine.launcher.play_pause()
        if act == "next_track":
            return self.engine.launcher.next_track()
        if act == "previous_track":
            return self.engine.launcher.previous_track()
        if act == "summarize_pdf":
            pdf = self._resolve_pdf_from_command(arg)
            return self.ai.summarize_pdf(pdf) if pdf else "Please select or copy a PDF file first."
        if act == "run_macro":
            return self.run_macro(arg)
        if act == "analyze_screen":
            shot = self.engine.screenshot.capture(filename_prefix="jarvis_vision")
            return self.ai.analyze_image(shot, arg or "Describe what is on this screen.")
        if act == "organize_desktop":
            return self.engine.file_manager.organize_folder(Path.home() / "Desktop", dry_run=self.config.dry_run)
        if act == "rollback_organize":
            return self.engine.file_manager.rollback_last_organize()
        if act == "mission_control":
            self.engine.set_mode(InteractionMode.MISSION)
            if self.on_open_mission is not None:
                self.on_open_mission()
            return "Switched to 3D Spacecraft Mission Control mode."
        if act == "mission_hold" and self.on_mission_command is not None:
            return self.on_mission_command("WAYPOINT_HOLD")
        if act == "coding_mode":
            return self.run_macro("coding")
        if act == "scroll_up":
            self.engine.mouse.scroll(320)
            return "Scrolled up."
        if act == "scroll_down":
            self.engine.mouse.scroll(-320)
            return "Scrolled down."
        if act == "copy":
            return self.engine.file_manager.copy()
        if act == "paste":
            return self.engine.file_manager.paste()
        if act == "undo":
            return self.engine.file_manager.undo()
        if act == "redo":
            return self.engine.file_manager.redo()
        if act == "switch_window":
            return self.engine.launcher.task_switch()
        return None

    def run_macro(self, macro_name: str) -> str:
        """Execute a multi-step workflow macro from config.macros."""
        key = macro_name.strip().lower()
        macros = getattr(self.config, "macros", {})
        macro = macros.get(key)
        if not macro:
            return f"Unknown macro '{macro_name}'. Available: {', '.join(macros.keys())}"
        steps: list[str] = []
        for app in macro.get("apps", []):
            steps.append(self.engine.launcher.open_app(str(app)))
        if "volume" in macro:
            v = self.engine.volume.set_volume(int(macro["volume"]))
            steps.append(f"Volume {v}%")
        if "brightness" in macro:
            b = self.engine.brightness.set_brightness(int(macro["brightness"]))
            steps.append(f"Brightness {b}%")
        return f"{key.title()} mode activated: " + "; ".join(steps)

    def _check_passphrase(self, raw_cmd: str, action_label: str) -> Optional[str]:
        """Require configured critical_passphrase and optional Two-Key interlock."""
        phrase = getattr(self.config, "critical_passphrase", "").strip()
        if phrase and phrase.lower() not in raw_cmd.lower():
            msg = f"Safety passphrase required to {action_label}."
            if self.blackbox is not None:
                self.blackbox.record("SECURITY", gesture="PASSPHRASE_DENY", detail=msg)  # type: ignore[attr-defined]
            return msg

        if getattr(self.config, "two_key_interlock_enabled", False) and self.interlock is not None:
            ok, gate_msg = self.interlock.consume_if_armed(action_label)  # type: ignore[attr-defined]
            if not ok:
                if self.blackbox is not None:
                    self.blackbox.record("SECURITY", gesture="INTERLOCK_DENY", detail=gate_msg)  # type: ignore[attr-defined]
                return gate_msg
        return None

    def execute_command(self, command: str, speak_response: bool = True, _from_trainer: bool = False) -> str:
        """Route a bilingual command (English, Hindi, Hinglish) to tools or the AI agent."""
        raw_cmd = command.strip()
        cmd = normalize_bilingual(raw_cmd)
        low = cmd.lower()
        core = strip_hinglish_fillers(cmd).lower()
        response: Optional[str] = None

        # 0. Voice Phrase Training ("train <phrase> to <command>" / "seekho <phrase> -> <command>")
        if not _from_trainer and (
            m_tr := re.match(
                r"^(?:train|learn|seekho|sikho)\s+(?:jab\s+main\s+bolu\s+)?(.+?)\s*(?:->|to|then|tab|karo\s+to)\s+(.+)$",
                cmd,
                flags=re.IGNORECASE,
            )
        ):
            response = self.trainer.train(m_tr.group(1), m_tr.group(2))
            self._log(f"JARVIS: {response}")
            if speak_response:
                self.tts.speak(response)
            return response

        if not _from_trainer:
            learned_cmd = self.trainer.match(raw_cmd)
            if learned_cmd:
                return self.execute_command(learned_cmd, speak_response=speak_response, _from_trainer=True)

        # 1. Wake / Sleep / Shutdown controls
        if self._is_wake_command(low):
            self._sleeping = False
            self._always_awake = True
            self._awake_until = time.monotonic() + self.config.wake_window_seconds
            if self.on_wake_ui is not None:
                self.on_wake_ui()
            response = "Main jaag gaya hoon! Bataiye kya madad karun?"
        elif self._is_sleep_command(low):
            self._sleeping = True
            self._always_awake = False
            self._awake_until = 0.0
            response = "Theek hai, main sone ja raha hoon. Uth jao Jarvis bolkar wapas bula lena."
            self._log(f"JARVIS: {response}")
            if speak_response:
                self.tts.speak(response)
            if self.on_sleep_ui is not None:
                self.on_sleep_ui()
            return response
        elif self._is_exit_command(low):
            response = "Goodbye! Shutting down Jarvis."
            self._log(f"JARVIS: {response}")
            if speak_response:
                self.tts.speak(response)
            if self.on_close_app is not None:
                self.on_close_app()
            return response

        # 2. Instant English / Hinglish conversation
        elif low in ("jarvis", "hey jarvis", "hi jarvis", "hello jarvis", "are you there", "sun rahe ho", "suno"):
            self._sleeping = False
            response = "Yes, I am listening! How can I help you?"
        elif low in ("hello", "hi", "hey", "namaste", "hello bhai", "hi bro"):
            response = "Hello! Main Jarvis hoon. Aap mujhse kuch bhi poochh sakte hain ya koi bhi kaam bol sakte hain."
        elif any(p in low for p in ("how are you", "kaise ho", "kya haal hai", "kya hal hai")):
            response = "Main bilkul badhiya hoon aur saare systems online hain! Aap kaise hain?"
        elif any(p in low for p in ("who are you", "what is your name", "kaun ho", "tumhara naam")):
            response = "Main Jarvis hoon, aapka AI gesture aur voice desktop assistant."
        elif any(p in low for p in ("thank you", "thanks", "shukriya", "dhanyawad")):
            response = "You are welcome! Aur koi madad chahiye?"
        elif low in ("bye", "goodbye", "alvida"):
            response = "Goodbye! Jaroorat padne par Uth jao Jarvis bol dena."
        elif any(p in low for p in ("what time", "current time", "time kya hua", "kitne baje")):
            response = f"Abhi {time.strftime('%I:%M %p')} baj rahe hain."
        elif any(p in low for p in ("what is the date", "today date", "today's date", "date kya hai", "aaj kya date")):
            response = f"Aaj {time.strftime('%A, %d %B %Y')} hai."
        elif "joke" in low:
            response = "Why do programmers prefer dark mode? Because light attracts bugs!"
        elif low in ("help", "what can you do", "kya kar sakte ho"):
            response = (
                "Main apps khol sakta hoon, YouTube ya Google search kar sakta hoon, folders bana ya merge kar sakta hoon, "
                "volume brightness control kar sakta hoon, PDF summarize kar sakta hoon, aur kisi bhi sawal ka jawab de sakta hoon."
            )

        # 3. System Status (Battery / CPU / RAM)
        elif any(k in low for k in ("battery", "cpu", "ram usage", "system status", "system health")):
            response = self.engine.launcher.get_system_status()

        # 3b. Workflow Macros ("coding mode", "study mode", "meeting mode", "relax mode")
        elif any(f"{m} mode" in low for m in getattr(self.config, "macros", {})):
            matched = next(m for m in self.config.macros if f"{m} mode" in low)
            response = self.run_macro(matched)

        # 4. Mode switches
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
        elif any(k in low for k in ("mission mode", "mission control", "3d spacecraft", "3d twin")):
            self.engine.set_mode(InteractionMode.MISSION)
            if self.on_open_mission is not None:
                self.on_open_mission()
            response = "Switched to 3D Spacecraft Mission Control mode."
        elif any(k in low for k in ("waypoint hold", "mission hold", "hold position")):
            if self.on_mission_command is not None:
                response = self.on_mission_command("WAYPOINT_HOLD")
            else:
                response = "Mission Uplink -> WAYPOINT_HOLD"
        elif any(k in low for k in ("return to launch", "mission rtl")):
            guard = self._check_passphrase(raw_cmd, "return to launch")
            if guard:
                response = guard
            elif self.on_mission_command is not None:
                response = self.on_mission_command("RTL")
            else:
                response = "Mission Uplink -> RTL"

        # 5. Virtual keyboard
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

        # 6. Voice Dictation ("type ..." / "likho ...")
        elif low.startswith("type "):
            to_type = raw_cmd[5:].strip() if raw_cmd.lower().startswith("type ") else cmd[5:].strip()
            self.engine.mouse.type_text(to_type)
            response = f"Typed: {to_type}"
        elif m := re.match(r"^(?:likho|type karo)\s+(.+)$", low):
            to_type = m.group(1).strip()
            self.engine.mouse.type_text(to_type)
            response = f"Typed: {to_type}"

        # 7. Create Folder ("create folder X" / "naya folder X banao")
        elif m := re.search(r"(?:create|make|new|naya)\s+folder\s+([a-zA-Z0-9 _\-]+?)(?:\s+banao)?$", low):
            response = self.engine.launcher.create_folder(m.group(1).strip())

        # 8. YouTube Play & Google Search in Hindi/Hinglish/English
        elif "youtube" in low and any(k in low for k in ("play", "search", "pe", "par", "chalao")):
            q = re.sub(r"\b(on|in|pe|par)?\s*youtube\b|\b(play|search|chalao|karo|song|video)\b", " ", low)
            q = re.sub(r"\s+", " ", q).strip()
            response = self.engine.launcher.play_youtube(q)
        elif low.startswith("search ") or "google pe " in low or "google par " in low:
            q = re.sub(r"^(search|google\s+(?:pe|par)?)\s*|\b(search|karo|for)\b", " ", low)
            q = re.sub(r"\s+", " ", q).strip()
            response = self.engine.launcher.search_google(q)

        # 9. Open selected item OR named app/folder (handles "bhai notepad open", "open chrome", fuzzy apps)
        elif low in ("open this", "open selected", "open it", "open file", "open folder") or core in ("open this", "open selected", "open it"):
            self.engine.mouse.press_key("enter")
            response = "Opened selected item."
        elif m := re.match(r"^(?:open|launch)\s+(.+?)(?:\s+(?:karo|kar do|kar de|please))?$", core, flags=re.IGNORECASE):
            resolved = resolve_app_fuzzy(m.group(1).strip(), list(self.config.apps.keys()))
            response = self.engine.launcher.open_app(resolved)
        elif m := re.match(r"^([a-zA-Z0-9 _\.-]+?)\s+open(?:\s+(?:karo|kar do|kar de))?$", core, flags=re.IGNORECASE):
            resolved = resolve_app_fuzzy(m.group(1).strip(), list(self.config.apps.keys()))
            response = self.engine.launcher.open_app(resolved)

        # 9b. Natural Hinglish Scroll, Close Window & Browser Tab controls
        elif any(k in low for k in ("scroll up", "upar scroll", "upar jao", "page upar")):
            self.engine.mouse.scroll(320)
            response = "Scrolled up."
        elif any(k in low for k in ("scroll down", "neeche scroll", "neeche jao", "page neeche")):
            self.engine.mouse.scroll(-320)
            response = "Scrolled down."
        elif any(k in low for k in ("close window", "window band", "close this app", "is app ko band")):
            self.engine.mouse.send_hotkey("alt", "f4")
            response = "Closed active window."
        elif any(k in low for k in ("new tab", "naya tab")):
            self.engine.mouse.send_hotkey("ctrl", "t")
            response = "Opened new browser tab."

        # 10. Screenshot, Clipboard, File Ops & Merge
        elif "screenshot" in low or "take a picture" in low:
            path = self.engine.screenshot.capture()
            response = f"Screenshot saved to {path.name}."
        elif low in ("copy", "copy that", "copy karo"):
            response = self.engine.file_manager.copy()
        elif low in ("paste", "paste it", "paste karo"):
            response = self.engine.file_manager.paste()
        elif low in ("undo", "undo that", "undo karo"):
            response = self.engine.file_manager.undo()
        elif low in ("redo", "redo that", "redo karo"):
            response = self.engine.file_manager.redo()
        elif "delete file" in low or low in ("delete", "delete karo") or low.startswith("delete "):
            guard = self._check_passphrase(raw_cmd, "delete selected items")
            response = guard if guard else self.engine.file_manager.delete_selected()
        elif "rollback organize" in low or "undo organize" in low:
            response = self.engine.file_manager.rollback_last_organize()
        elif (
            "organize desktop" in low
            or "organize downloads" in low
            or "organize documents" in low
            or "organize folder" in low
        ):
            guard = self._check_passphrase(raw_cmd, "organize folder")
            if guard:
                response = guard
            else:
                home = Path.home()
                if "downloads" in low:
                    target_dir = home / "Downloads"
                elif "documents" in low:
                    target_dir = home / "Documents"
                else:
                    target_dir = home / "Desktop"
                response = self.engine.file_manager.organize_folder(
                    target_dir, dry_run=self.config.dry_run
                )
        elif "merge folder" in low or "merge folders" in low:
            if self.engine.on_merge_folders is not None:
                response = self.engine.on_merge_folders()
            else:
                response = self.engine.file_manager.merge_selected_or_picked(
                    move_items=self.config.merge_move_files
                )

        # 11. System controls
        elif "lock screen" in low or "lock computer" in low or "lock pc" in low:
            guard = self._check_passphrase(raw_cmd, "lock the screen")
            response = guard if guard else self.engine.launcher.lock_screen()
        elif "minimize all" in low or "show desktop" in low or "sab minimize" in low:
            response = self.engine.launcher.minimize_all_windows()
        elif "switch window" in low or "task switch" in low or "alt tab" in low:
            response = self.engine.launcher.task_switch()

        # 12. Media controls
        elif any(k in low for k in ("play music", "pause music", "play pause", "pause", "resume music", "gaana chalao", "gana chalao")):
            response = self.engine.launcher.play_pause()
        elif "next song" in low or "next track" in low:
            response = self.engine.launcher.next_track()
        elif "previous song" in low or "previous track" in low:
            response = self.engine.launcher.previous_track()

        # 13. Volume & Brightness (English + Hinglish)
        elif "mute" in low:
            response = self.engine.volume.mute_toggle()
        elif m := re.search(r"(?:set\s+)?volume(?:\s+to)?\s+(\d{1,3})", low):
            val = self.engine.volume.set_volume(int(m.group(1)))
            response = f"Volume set to {val} percent."
        elif "volume" in low and ("up" in low or "increase" in low):
            val = self.engine.volume.change_volume(10)
            response = f"Volume set to {val} percent."
        elif "volume" in low and ("down" in low or "decrease" in low):
            val = self.engine.volume.change_volume(-10)
            response = f"Volume set to {val} percent."
        elif m := re.search(r"(?:set\s+)?brightness(?:\s+to)?\s+(\d{1,3})", low):
            val = self.engine.brightness.set_brightness(int(m.group(1)))
            response = f"Brightness set to {val} percent."
        elif "brightness" in low and ("up" in low or "increase" in low):
            val = self.engine.brightness.change_brightness(15)
            response = f"Brightness set to {val} percent."
        elif "brightness" in low and ("down" in low or "decrease" in low):
            val = self.engine.brightness.change_brightness(-15)
            response = f"Brightness set to {val} percent."

        # 14. PDF Summarization & Screen Vision AI
        elif "summarize" in low and "pdf" in low:
            pdf_path = self._resolve_pdf_from_command(raw_cmd)
            if pdf_path is None:
                response = "Please select or copy a PDF file first, or specify its path."
            else:
                response = self.ai.summarize_pdf(pdf_path)
        elif any(
            k in low
            for k in (
                "what is on my screen",
                "what's on my screen",
                "read my screen",
                "explain this error",
                "analyze screen",
                "screen par kya",
                "screen dekho",
            )
        ):
            shot = self.engine.screenshot.capture(filename_prefix="jarvis_vision")
            if self.engine.mouse.dry_run:
                response = f"[Dry-Run] Analyze screen ({shot.name})"
            else:
                response = self.ai.analyze_image(shot, raw_cmd)

        # 15. General Agentic AI ("Chalta Firta AI": multi-turn LLM + tool calling + math + live web fallback)
        if response is None:
            response = self.ai.ask_agent(raw_cmd, self._run_agent_tool)

        if self.blackbox is not None:
            self.blackbox.record(  # type: ignore[attr-defined]
                "VOICE",
                mode=self.engine.mode.value,
                gesture="VOICE_CMD",
                detail=f"{raw_cmd[:100]} -> {response[:120]}",
            )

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
