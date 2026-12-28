"""AI assistant backend supporting OpenAI, Gemini, Ollama (offline), and PDF summarization."""

from __future__ import annotations

import re
import zlib
from collections import Counter
from pathlib import Path
from typing import List, Optional

import requests

from config import AppConfig


SYSTEM_PROMPT = (
    "You are JARVIS, a concise, helpful desktop AI assistant. "
    "Give clear, direct answers suitable for speaking aloud via text-to-speech."
)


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
    """Multi-provider LLM client (OpenAI, Gemini, Ollama) with offline fallback."""

    def __init__(self, config: AppConfig) -> None:
        self.config = config

    def active_provider(self) -> str:
        """Resolve which AI backend will handle requests."""
        pref = (self.config.ai_provider or "auto").lower()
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
            resp = requests.get(f"{self.config.ollama_base_url.rstrip('/')}/api/tags", timeout=0.6)
            return resp.status_code == 200
        except Exception:
            return False

    def ask(self, prompt: str, system_prompt: str = SYSTEM_PROMPT) -> str:
        """Send a prompt to the configured LLM provider with smart fallback."""
        provider = self.active_provider()
        error_note: Optional[str] = None
        try:
            if provider == "openai" and self.config.openai_api_key:
                return self._ask_openai(prompt, system_prompt)
            if provider == "gemini" and self.config.gemini_api_key:
                return self._ask_gemini(prompt, system_prompt)
            if provider == "ollama":
                return self._ask_ollama(prompt, system_prompt)
        except Exception as exc:
            error_note = f"{provider} unavailable ({exc})"
            # Try local Ollama automatically if cloud API fails (e.g. 429 quota exceeded)
            if provider in ("openai", "gemini") and self._is_ollama_available():
                try:
                    return self._ask_ollama(prompt, system_prompt)
                except Exception:
                    pass

        if error_note:
            if "429" in error_note:
                return (
                    "My OpenAI API quota or rate limit is reached (HTTP 429). "
                    "You can still use all voice commands like 'open chrome', 'take a screenshot', "
                    "'merge folders', 'volume up', or add a Gemini key / run Ollama locally for full AI chat."
                )
            return (
                f"AI backend error: {error_note}. "
                "Local commands like 'open chrome', 'time kya hua', 'screenshot', and 'merge folders' still work."
            )

        return (
            "Offline mode active. Configure OPENAI_API_KEY, GEMINI_API_KEY, "
            "or run Ollama locally for full conversational AI. I can still execute all desktop gestures and summarize PDFs locally."
        )

    def _ask_openai(self, prompt: str, system_prompt: str) -> str:
        resp = requests.post(
            "https://api.openai.com/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {self.config.openai_api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.config.openai_model,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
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
        resp = requests.post(
            url,
            json={
                "systemInstruction": {"parts": [{"text": system_prompt}]},
                "contents": [{"parts": [{"text": prompt}]}],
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
        resp = requests.post(
            url,
            json={
                "model": self.config.ollama_model,
                "stream": False,
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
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
