"""Trained Hinglish/Hindi/English Speech NLU, ASR phonetic corrector, and custom phrase trainer."""

from __future__ import annotations

import difflib
import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from config import MODELS_DIR


VOICE_TRAIN_FILE = MODELS_DIR / "voice_training.json"

_HINDI_TO_HINGLISH: Tuple[Tuple[str, str], ...] = (
    ("जार्विस", "jarvis"),
    ("जारविस", "jarvis"),
    ("सर्विस", "jarvis"),
    ("उठ जाओ", "uth jao"),
    ("उठ जा", "uth jao"),
    ("उठो", "uth jao"),
    ("जाग जाओ", "uth jao"),
    ("सो जाओ", "so jao"),
    ("सो जा", "so jao"),
    ("चुप हो जाओ", "so jao"),
    ("बंद हो जाओ", "band ho jao"),
    ("खोल दो", "open"),
    ("खोल दे", "open"),
    ("खोलो", "open"),
    ("खोलिए", "open"),
    ("चालू करो", "open"),
    ("शुरू करो", "open"),
    ("चलाओ", "play"),
    ("बजाओ", "play"),
    ("रोक दो", "pause"),
    ("रोको", "pause"),
    ("अगला गाना", "next song"),
    ("पिछला गाना", "previous song"),
    ("आवाज़", "volume"),
    ("आवाज", "volume"),
    ("वॉल्यूम", "volume"),
    ("साउंड", "volume"),
    ("बढ़ाओ", "up"),
    ("बढ़ा दो", "up"),
    ("तेज करो", "up"),
    ("ज़्यादा करो", "up"),
    ("ज्यादा करो", "up"),
    ("कम करो", "down"),
    ("कम कर दो", "down"),
    ("धीमा करो", "down"),
    ("घटाओ", "down"),
    ("रोशनी", "brightness"),
    ("ब्राइटनेस", "brightness"),
    ("चमक", "brightness"),
    ("स्क्रीनशॉट", "screenshot"),
    ("कॉपी", "copy"),
    ("पेस्ट", "paste"),
    ("मिलाओ", "merge folders"),
    ("मर्ज", "merge folders"),
    ("कीबोर्ड", "keyboard"),
    ("लॉक", "lock screen"),
    ("स्क्रॉल", "scroll"),
    ("ऊपर", "up"),
    ("नीचे", "down"),
    ("कितने बजे", "what time"),
    ("समय", "what time"),
    ("टाइम", "what time"),
    ("तारीख", "what is the date"),
    ("बैटरी", "battery"),
    ("कैसे हो", "kaise ho"),
    ("क्या हाल है", "kaise ho"),
    ("कौन हो", "who are you"),
    ("तुम्हारा नाम", "who are you"),
    ("शुक्रिया", "thank you"),
    ("धन्यवाद", "thank you"),
    ("चुटकुला", "joke"),
    ("जोक", "joke"),
    ("गूगल", "google"),
    ("यूट्यूब", "youtube"),
    ("क्रोम", "chrome"),
    ("नोटपैड", "notepad"),
    ("कैलकुलेटर", "calculator"),
    ("एक्सप्लोरर", "explorer"),
    ("फोल्डर", "folder"),
    ("टाइप करो", "type"),
    ("लिखो", "type"),
    ("लिख दो", "type"),
    ("सर्च करो", "search"),
    ("खोजो", "search"),
    ("ढूंढो", "search"),
    ("बताओ", "tell me"),
    ("समझाओ", "explain"),
    ("क्या होता है", "what is"),
    ("क्या है", "what is"),
    ("भाई", "bhai"),
    ("यार", "yaar"),
)

_PHONETIC_FIXES: Tuple[Tuple[str, str], ...] = (
    (r"\b(?:utha\s+jao|utho\s+jao|oodh\s+jao|utha\s+ja|uth\s+ja|jag\s+jao|jaag\s+ja)\b", "uth jao"),
    (r"\b(?:soo\s+jao|sojao|so\s+jaa|soja)\b", "so jao"),
    (r"\b(?:bandh\s+ho\s+jao|band\s+ho\s+ja|band\s+ho\s+jaao)\b", "band ho jao"),
    (r"\b(?:note\s*pad|not\s*pad|nod\s*pad|noteped|note\s+pet)\b", "notepad"),
    (r"\b(?:v\s*s\s*code|vs\s*code|visual\s*studio)\b", "vscode"),
    (r"\b(?:calculater|calci|calc)\b", "calculator"),
    (r"\b(?:kroam|krome|chrom)\b", "chrome"),
    (r"\b(?:you\s*tube|utube)\b", "youtube"),
    (r"\b(?:a+wa+[zj]|ava+[zj])\b", "volume"),
    (r"\b(?:roshni|chamak)\b", "brightness"),
    (r"\b(?:badhao|badao|badha\s+do|badha\s+de|zyada\s+karo|jyada\s+karo|tez\s+karo)\b", "up"),
    (r"\b(?:kam\s+karo|kam\s+kar\s+do|kam\s+kar\s+de|ghatao|ghata\s+do|dheema\s+karo)\b", "down"),
    (r"\b(?:kholo|khol\s+do|khol\s+de|khol\s+na|chalu\s+karo|chalu\s+kar|nikalo)\b", "open"),
    (r"\b(?:likh\s+do|likh\s+de|type\s+kar\s+do|type\s+karo)\b", "likho"),
    (r"\b(?:samjhao|samjha\s+do|samjha\s+de)\b", "explain"),
    (r"\b(?:batao|bata\s+do|bata\s+de)\b", "tell me"),
    (r"\b(?:screen\s*shot|photo\s+khicho|screen\s+capture)\b", "screenshot"),
)

_COMPILED_PHONETIC: Tuple[Tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(pat, flags=re.IGNORECASE), repl) for pat, repl in _PHONETIC_FIXES
)

_FILLER_RE = re.compile(
    r"\b(?:bhai|bro|yaar|zara|jara|please|pls|ek\s+kaam\s+karo|ek\s+kam\s+kar|merko|mujhe|mere\s+liye|abhi|tum|tu|karna|hoga)\b",
    flags=re.IGNORECASE,
)

_INTENT_ANCHORS = frozenset({
    "jarvis", "uth", "wake", "so", "sleep", "open", "play", "pause", "youtube",
    "google", "search", "volume", "brightness", "battery", "screenshot", "notepad",
    "chrome", "calculator", "vscode", "explorer", "mission", "organize", "rollback",
    "merge", "copy", "paste", "undo", "redo", "delete", "lock", "scroll", "type",
    "likho", "explain", "what", "who", "how", "why", "summarize", "pdf", "time",
    "date", "coding", "study", "meeting", "relax", "keyboard",
})


def normalize_bilingual(text: str) -> str:
    """Normalize Devanagari Hindi words + common Hinglish ASR errors into clean intent text."""
    out = text.strip()
    for src, dst in _HINDI_TO_HINGLISH:
        out = out.replace(src, f" {dst} ")
    out = re.sub(r"\s+", " ", out).strip()
    for rx, repl in _COMPILED_PHONETIC:
        out = rx.sub(repl, out)
    return re.sub(r"\s+", " ", out).strip()


def strip_hinglish_fillers(text: str) -> str:
    cleaned = _FILLER_RE.sub(" ", text)
    return re.sub(r"\s+", " ", cleaned).strip(" ,.!?")


def pick_best_transcript(candidates: Iterable[Tuple[str, float]]) -> str:
    """Score bilingual (EN+HI) ASR candidates by confidence + command/intent richness."""
    best_text = ""
    best_score = -1.0
    for raw, conf in candidates:
        txt = raw.strip()
        if not txt:
            continue
        norm = normalize_bilingual(txt).lower()
        tokens = set(re.findall(r"[a-z0-9]+", norm))
        anchor_hits = len(tokens & _INTENT_ANCHORS)
        # Reward meaningful length and recognized domain anchors alongside acoustic confidence
        length_bonus = min(len(tokens), 6) * 0.04
        score = float(conf) + anchor_hits * 0.28 + length_bonus
        if score > best_score:
            best_score = score
            best_text = txt
    return best_text


def clean_search_topic(query: str) -> str:
    """Turn natural Hinglish/English question into a crisp Wikipedia/search query."""
    norm = normalize_bilingual(query)
    cleaned = strip_hinglish_fillers(norm)
    cleaned = re.sub(
        r"^(?:explain|tell me about|tell me|what is|who is|how does|how to|why is|kya hota hai|kya hai|ke baare mein|baare mein)(?:\s+ki)?\s+",
        "",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s+(?:kya hota hai|kya hai|ke baare mein|in \d+ lines?|short me|briefly)$", "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", cleaned).strip(" ?.!,'\"") or query.strip()


class VoiceTrainer:
    """Stores & fuzzy-matches user-taught voice phrase -> desktop/AI command mappings."""

    def __init__(self, rules_path: Path = VOICE_TRAIN_FILE) -> None:
        self.rules_path = Path(rules_path)
        self.rules: Dict[str, str] = {}
        self.load()

    def load(self) -> None:
        if not self.rules_path.exists():
            self.rules = {}
            return
        try:
            data = json.loads(self.rules_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                self.rules = {str(k).strip().lower(): str(v).strip() for k, v in data.items() if str(k).strip() and str(v).strip()}
        except Exception:
            self.rules = {}

    def save(self) -> None:
        self.rules_path.parent.mkdir(parents=True, exist_ok=True)
        self.rules_path.write_text(json.dumps(self.rules, indent=2, ensure_ascii=False), encoding="utf-8")

    def train(self, phrase: str, command: str) -> str:
        key = strip_hinglish_fillers(normalize_bilingual(phrase)).lower()
        target = command.strip()
        if not key or not target:
            raise ValueError("Both trigger phrase and target command are required.")
        self.rules[key] = target
        self.save()
        return f"Learned voice rule: '{key}' -> '{target}'"

    def delete(self, phrase: str) -> bool:
        key = strip_hinglish_fillers(normalize_bilingual(phrase)).lower()
        if key in self.rules:
            del self.rules[key]
            self.save()
            return True
        if phrase.strip().lower() in self.rules:
            del self.rules[phrase.strip().lower()]
            self.save()
            return True
        return False

    def match(self, text: str, cutoff: float = 0.80) -> Optional[str]:
        if not self.rules:
            return None
        cand = strip_hinglish_fillers(normalize_bilingual(text)).lower()
        if cand in self.rules:
            return self.rules[cand]
        best = difflib.get_close_matches(cand, list(self.rules.keys()), n=1, cutoff=cutoff)
        if best:
            return self.rules[best[0]]
        return None


def resolve_app_fuzzy(spoken_target: str, known_apps: Sequence[str]) -> str:
    """Resolve slightly mispronounced app names using fuzzy similarity."""
    t = strip_hinglish_fillers(spoken_target).lower().strip()
    if t in known_apps:
        return t
    matches = difflib.get_close_matches(t, list(known_apps), n=1, cutoff=0.72)
    return matches[0] if matches else spoken_target.strip()
