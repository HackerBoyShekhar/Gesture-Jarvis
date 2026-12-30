"""AI assistant backend supporting OpenAI, Gemini, Ollama (offline), and PDF summarization."""

from __future__ import annotations

import ast
import json
import math
import operator
import re
import zlib
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, List, Optional

import requests

from config import AppConfig


SYSTEM_PROMPT = (
    "You are JARVIS, a smart, friendly bilingual (English and Hinglish/Hindi) desktop AI assistant. "
    "Understand English, Hindi, and Hinglish naturally. "
    "Keep replies concise and natural for speaking aloud (use Romanized Hinglish or English so Windows TTS pronounces clearly)."
)

AGENT_SYSTEM_PROMPT = (
    SYSTEM_PROMPT
    + "\nIf the user wants you to perform a desktop/system action, reply ONLY with valid JSON: "
    '{"action": "<tool>", "arg": "<argument>", "reply": "<short spoken confirmation>"}.\n'
    "Available tools: open_app, web_search, youtube_play, create_folder, set_volume, "
    "set_brightness, screenshot, merge_folders, organize_desktop, rollback_organize, "
    "mission_control, mission_hold, run_macro, type_text, scroll_up, scroll_down, "
    "copy, paste, undo, redo, system_status, lock_screen, minimize_all, switch_window, "
    "play_pause, next_track, previous_track, summarize_pdf, analyze_screen.\n"
    "If no tool is needed, just answer conversationally in clear, friendly plain text."
)

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def try_eval_math(text: str) -> Optional[str]:
    """Safely evaluate simple math expressions found in user queries without eval()."""
    cleaned = text.lower()
    for word, sym in (
        ("plus", "+"), ("minus", "-"), ("times", "*"), ("multiplied by", "*"),
        ("into", "*"), ("divide by", "/"), ("divided by", "/"), ("x", "*"),
    ):
        cleaned = re.sub(rf"\b{re.escape(word)}\b", f" {sym} ", cleaned)

    # Extract math-like expression containing at least one operator and digits
    m = re.search(r"([0-9\s\.\+\-\*/%\(\)]{3,})", cleaned)
    if not m:
        return None
    expr = m.group(1).strip()
    if not any(op in expr for op in ("+", "-", "*", "/", "%")):
        return None
    try:
        node = ast.parse(expr, mode="eval").body
    except SyntaxError:
        return None

    def _eval(n: ast.AST) -> float:
        if isinstance(n, ast.Constant) and isinstance(n.value, (int, float)):
            return float(n.value)
        if isinstance(n, ast.UnaryOp) and type(n.op) in _SAFE_OPS:
            return float(_SAFE_OPS[type(n.op)](_eval(n.operand)))
        if isinstance(n, ast.BinOp) and type(n.op) in _SAFE_OPS:
            right = _eval(n.right)
            if isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                raise ZeroDivisionError
            return float(_SAFE_OPS[type(n.op)](_eval(n.left), right))
        raise ValueError("Unsupported expression")

    try:
        val = _eval(node)
        if abs(val - round(val)) < 1e-9:
            return f"The answer is {int(round(val))}."
        return f"The answer is {val:.4g}."
    except Exception:
        return None


def extract_pdf_text(pdf_path: str | Path, max_chars: int = 18000) -> str:
    """Extract readable text from a PDF file using pypdf, PyMuPDF, or a pure-Python fallback."""
    path = Path(pdf_path)
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")

    # 1. Try pypdf / PyPDF2
    for mod_name in ("pypdf", "PyPDF2"):
        try:
            mod = __import__(mod_name)
            reader = mod.PdfReader(str(path))
            chunks = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(chunks).strip()
            if text:
                return text[:max_chars]
        except Exception:
            pass

    # 2. Try PyMuPDF (fitz)
    try:
        import fitz  # type: ignore

        with fitz.open(str(path)) as doc:
            text = "\n".join(page.get_text("text") for page in doc).strip()
            if text:
                return text[:max_chars]
    except Exception:
        pass

    # 3. Lightweight pure-Python PDF stream fallback (handles FlateDecode, ASCII85+Flate, & raw text)
    import base64

    raw = path.read_bytes()
    extracted: List[str] = []

    def _extract_tj(data: bytes) -> None:
        decoded = data.decode("latin-1", errors="ignore")
        for match in re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)\s*Tj", decoded):
            cleaned = match.replace(r"\(", "(").replace(r"\)", ")").replace(r"\\", "\\")
            if cleaned.strip():
                extracted.append(cleaned)
        for arr in re.findall(r"\[(.*?)\]\s*TJ", decoded, flags=re.DOTALL):
            parts = re.findall(r"\(([^()\\]*(?:\\.[^()\\]*)*)\)", arr)
            line = "".join(p.replace(r"\(", "(").replace(r"\)", ")") for p in parts)
            if line.strip():
                extracted.append(line)

    _extract_tj(raw)
    for stream in re.findall(rb"stream\r?\n(.*?)endstream", raw, flags=re.DOTALL):
        candidates = [stream]
        stripped = stream.strip()
        if stripped.endswith(b"~>"):
            try:
                candidates.append(base64.a85decode(stripped, adobe=True))
            except Exception:
                pass
        else:
            try:
                candidates.append(base64.a85decode(stripped + b"~>", adobe=True))
            except Exception:
                pass
        for cand in candidates:
            try:
                _extract_tj(zlib.decompress(cand))
                break
            except Exception:
                continue

    combined = " ".join(extracted)
    combined = re.sub(r"\s+", " ", combined).strip()
    return combined[:max_chars]


def extractive_summary(text: str, max_sentences: int = 4) -> str:
    """Offline extractive fallback summarizer using term-frequency sentence scoring."""
    clean = re.sub(r"\s+", " ", text).strip()
    if not clean:
        return "The document does not contain extractable text."

    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", clean) if len(s.strip()) > 20]
    if len(sentences) <= max_sentences:
        return " ".join(sentences) if sentences else clean[:500]

    words = re.findall(r"[a-zA-Z]{3,}", clean.lower())
    stopwords = {
        "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
        "have", "has", "had", "not", "but", "you", "your", "can", "will", "into",
    }
    freq = Counter(w for w in words if w not in stopwords)
    if not freq:
        return " ".join(sentences[:max_sentences])

    scored = []
    for idx, sent in enumerate(sentences):
        tokens = re.findall(r"[a-zA-Z]{3,}", sent.lower())
        score = sum(freq[t] for t in tokens) / max(len(tokens), 1)
        scored.append((score, idx, sent))

    top = sorted(scored, key=lambda x: x[0], reverse=True)[:max_sentences]
    top_ordered = sorted(top, key=lambda x: x[1])
    return " ".join(item[2] for item in top_ordered)


class AIAssistant:
    """Multi-provider agentic LLM client (OpenAI, Gemini, Ollama) with memory, math & web fallback."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.history: List[Dict[str, str]] = []

    def _remember(self, user_text: str, assistant_text: str) -> None:
        self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": assistant_text})
        if len(self.history) > 16:
            self.history = self.history[-16:]

    def active_provider(self) -> str:
        """Resolve which AI backend will handle requests (enforces strict Air-Gap isolation)."""
        airgap = bool(getattr(self.config, "airgap_mode", False))
        pref = (self.config.ai_provider or "auto").lower()
        if airgap:
            if pref == "offline":
                return "offline"
            if self._is_ollama_available():
                return "ollama"
            return "offline"
        if pref in ("openai", "gemini", "ollama", "offline"):
            return pref
        if self.config.gemini_api_key:
            return "gemini"
        if self.config.openai_api_key:
            return "openai"
        if self._is_ollama_available():
            return "ollama"
        return "offline"

    def _is_ollama_available(self) -> bool:
        try:
            url = self.config.ollama_base_url.rstrip("/")
            if getattr(self.config, "airgap_mode", False) and not any(
                h in url.lower() for h in ("localhost", "127.0.0.1", "[::1]")
            ):
                return False
            resp = requests.get(f"{url}/api/tags", timeout=0.6)
            return resp.status_code == 200
        except Exception:
            return False

    @staticmethod
    def _web_answer(query: str) -> Optional[str]:
        """Try Wikipedia REST summary + DuckDuckGo search snippets for free intelligent answers."""
        from urllib.parse import quote
        from voice_nlu import clean_search_topic

        topic = clean_search_topic(query)

        # 1. Clean Wikipedia REST summary API (great for explanations, facts, science, people)
        for cand in (topic, topic.title()):
            if not cand:
                continue
            try:
                url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{quote(cand.replace(' ', '_'))}"
                resp = requests.get(
                    url,
                    headers={"User-Agent": "GestureJARVIS/1.0"},
                    timeout=3.5,
                )
                if resp.status_code == 200:
                    data = resp.json()
                    if data.get("type") != "disambiguation":
                        extract = str(data.get("extract", "")).strip()
                        if extract:
                            sents = re.split(r"(?<=[.!?])\s+", extract)
                            short = " ".join(sents[:2]).strip()
                            if short:
                                return short[:420]
            except Exception:
                pass

        # 2. DuckDuckGo instant/web search fallback
        try:
            from duckduckgo_search import DDGS  # type: ignore

            with DDGS() as ddgs:
                results = list(ddgs.text(topic or query, max_results=2))
            if not results:
                return None
            snippets = [r.get("body", "").strip() for r in results if r.get("body")]
            if not snippets:
                return None
            combined = " ".join(snippets)
            sentences = re.split(r"(?<=[.!?])\s+", combined)
            answer = " ".join(sentences[:2]).strip()
            return answer[:380] if answer else snippets[0][:280]
        except Exception:
            return None

    def ask(self, prompt: str, system_prompt: str = SYSTEM_PROMPT) -> str:
        """Send a prompt to the configured LLM provider with math, Ollama, and web search fallback."""
        math_ans = try_eval_math(prompt)
        if math_ans is not None:
            self._remember(prompt, math_ans)
            return math_ans

        provider = self.active_provider()
        error_note: Optional[str] = None
        reply: Optional[str] = None
        try:
            if provider == "openai" and self.config.openai_api_key:
                reply = self._ask_openai(prompt, system_prompt)
            elif provider == "gemini" and self.config.gemini_api_key:
                reply = self._ask_gemini(prompt, system_prompt)
            elif provider == "ollama":
                reply = self._ask_ollama(prompt, system_prompt)
        except Exception as exc:
            error_note = f"{provider} unavailable ({exc})"
            if provider in ("openai", "gemini") and self._is_ollama_available():
                try:
                    reply = self._ask_ollama(prompt, system_prompt)
                except Exception:
                    pass

        if reply:
            self._remember(prompt, reply)
            return reply

        airgap = bool(getattr(self.config, "airgap_mode", False))
        if not airgap and (provider != "offline" or self.config.ai_provider == "auto"):
            web_reply = self._web_answer(prompt)
            if web_reply:
                self._remember(prompt, web_reply)
                return web_reply

        if error_note:
            if "429" in error_note:
                return (
                    "OpenAI API credits khatam hain (429). Settings mein free Gemini API key daalein ya local Ollama chalayein — "
                    "abhi main aapke desktop, voice, aur math/offline commands chalane ke liye ready hoon."
                )
            return f"AI backend error ({error_note}). Desktop aur voice commands active hain."

        return (
            "Main offline mode mein hoon. Live AI chat ke liye Gemini/OpenAI key ya local Ollama chalayein, "
            "ya mujhe desktop control, YouTube, Google search, math, aur PDF summary commands dein."
        )

    def ask_agent(
        self,
        prompt: str,
        tool_executor: Callable[[str, str], Optional[str]],
    ) -> str:
        """Ask the LLM with tool-execution capability so natural Hindi/English requests can trigger actions."""
        raw = self.ask(prompt, system_prompt=AGENT_SYSTEM_PROMPT)
        # Extract JSON action block if LLM returned a tool command
        match = re.search(r"\{[^{}]*\"action\"\s*:\s*\"[^\"]+\"[^{}]*\}", raw, flags=re.DOTALL)
        if match:
            try:
                data = json.loads(match.group(0))
                action = str(data.get("action", "")).strip().lower()
                arg = str(data.get("arg", "")).strip()
                spoken = str(data.get("reply", "")).strip()
                if action and action != "none":
                    tool_result = tool_executor(action, arg)
                    if tool_result:
                        return spoken or tool_result
            except Exception:
                pass
        return raw

    def _ask_openai(self, prompt: str, system_prompt: str) -> str:
        messages = [{"role": "system", "content": system_prompt}, *self.history[-8:], {"role": "user", "content": prompt}]
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self.config.openai_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.config.openai_model,
                "messages": messages,
                "temperature": 0.4,
                "max_tokens": 450,
            },
            timeout=25,
        )
        resp.raise_for_status()
        data = resp.json()
        return data["choices"][0]["message"]["content"].strip()

    def _ask_gemini(self, prompt: str, system_prompt: str) -> str:
        url = (
            f"https://generativelanguage.googleapis.com/v1beta/models/"
            f"{self.config.gemini_model}:generateContent?key={self.config.gemini_api_key}"
        )
        contents = [
            {
                "role": "model" if m["role"] == "assistant" else "user",
                "parts": [{"text": m["content"]}],
            }
            for m in self.history[-8:]
        ]
        contents.append({"role": "user", "parts": [{"text": prompt}]})
        resp = requests.post(
            url,
            json={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": contents,
                "generationConfig": {"temperature": 0.4, "maxOutputTokens": 450},
            },
            timeout=25,
        )
        resp.raise_for_status()
        data = resp.json()
        candidates = data.get("candidates", [])
        if not candidates:
            return "Gemini returned no response."
        parts = candidates[0].get("content", {}).get("parts", [])
        return "".join(p.get("text", "") for p in parts).strip()

    def _ask_ollama(self, prompt: str, system_prompt: str) -> str:
        url = f"{self.config.ollama_base_url.rstrip('/')}/api/chat"
        messages = [{"role": "system", "content": system_prompt}, *self.history[-8:], {"role": "user", "content": prompt}]
        resp = requests.post(
            url,
            json={
                "model": self.config.ollama_model,
                "stream": False,
                "messages": messages,
            },
            timeout=45,
        )
        resp.raise_for_status()
        data = resp.json()
        return data.get("message", {}).get("content", "").strip()

    def summarize_pdf(self, pdf_path: str | Path) -> str:
        """Read a PDF and return a concise summary via active LLM or offline fallback."""
        text = extract_pdf_text(pdf_path)
        if not text:
            return "I could not extract readable text from that PDF."

        provider = self.active_provider()
        if provider == "offline":
            return f"Offline PDF Summary ({Path(pdf_path).name}): {extractive_summary(text)}"

        prompt = (
            f"Summarize the following PDF document ({Path(pdf_path).name}) in 3 to 5 clear, "
            f"concise bullet points or sentences suitable for speaking aloud:\n\n{text[:12000]}"
        )
        summary = self.ask(prompt)
        if summary.startswith("AI backend error"):
            return f"Offline PDF Summary ({Path(pdf_path).name}): {extractive_summary(text)}"
        return summary

    def analyze_image(self, image_path: str | Path, prompt: str = "Describe what is on this screen and explain any error if visible.") -> str:
        """Analyze a screenshot or image using Gemini Vision, OpenAI Vision, or Ollama multimodal."""
        import base64
        import io
        from PIL import Image

        path = Path(image_path)
        if not path.is_file():
            return f"Image not found: {path}"

        img = Image.open(path).convert("RGB")
        img.thumbnail((1280, 1280))
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=82)
        b64 = base64.b64encode(buf.getvalue()).decode("ascii")

        provider = self.active_provider()
        try:
            if provider == "gemini" and self.config.gemini_api_key:
                url = (
                    f"https://generativelanguage.googleapis.com/v1beta/models/"
                    f"{self.config.gemini_model}:generateContent?key={self.config.gemini_api_key}"
                )
                resp = requests.post(
                    url,
                    json={
                        "systemInstruction": {"parts": [{"text": SYSTEM_PROMPT}]},
                        "contents": [{
                            "parts": [
                                {"text": prompt},
                                {"inlineData": {"mimeType": "image/jpeg", "data": b64}},
                            ]
                        }],
                    },
                    timeout=30,
                )
                resp.raise_for_status()
                parts = resp.json().get("candidates", [{}])[0].get("content", {}).get("parts", [])
                return "".join(p.get("text", "") for p in parts).strip() or "No vision response."

            if provider == "openai" and self.config.openai_api_key:
                resp = requests.post(
                    "https://api.openai.com/v1/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.config.openai_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.config.openai_model,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {
                                "role": "user",
                                "content": [
                                    {"type": "text", "text": prompt},
                                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                                ],
                            },
                        ],
                        "max_tokens": 400,
                    },
                    timeout=30,
                )
                resp.raise_for_status()
                return resp.json()["choices"][0]["message"]["content"].strip()

            if provider == "ollama":
                url = f"{self.config.ollama_base_url.rstrip('/')}/api/chat"
                resp = requests.post(
                    url,
                    json={
                        "model": self.config.ollama_model,
                        "stream": False,
                        "messages": [
                            {"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt, "images": [b64]},
                        ],
                    },
                    timeout=45,
                )
                resp.raise_for_status()
                return resp.json().get("message", {}).get("content", "").strip()
        except Exception as exc:
            return f"Screen Vision unavailable ({exc}). Screenshot saved at {path.name}."

        return f"Screen captured ({path.name}). Add a Gemini/OpenAI key or Ollama vision model in Settings to analyze screenshots."
