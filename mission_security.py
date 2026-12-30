"""Mission security modules: SHA-256 flight blackbox, biometric hand auth, and two-key interlock."""

from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

from config import ASSETS_DIR, MODELS_DIR
from hand_tracking import (
    INDEX_MCP,
    INDEX_PIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    PINKY_MCP,
    RING_MCP,
    RING_PIP,
    WRIST,
    HandData,
    distance_2d,
)


BLACKBOX_FILE = ASSETS_DIR / "mission_blackbox.jsonl"
BIO_PROFILE_FILE = MODELS_DIR / "operator_bio.json"


def _canonical_entry_digest(payload: Dict[str, Any]) -> str:
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


class BlackboxRecorder:
    """Tamper-evident SHA-256 hash-chained JSONL flight & action blackbox."""

    def __init__(self, log_path: Path = BLACKBOX_FILE) -> None:
        self.log_path = Path(log_path)
        self._lock = threading.RLock()
        self._seq = 0
        self._prev_hash = "GENESIS"
        self._latencies: Deque[float] = deque(maxlen=400)
        self._load_tail_state()

    def _load_tail_state(self) -> None:
        if not self.log_path.exists():
            return
        try:
            lines = [ln.strip() for ln in self.log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                return
            last = json.loads(lines[-1])
            self._seq = int(last.get("seq", len(lines) - 1)) + 1
            self._prev_hash = str(last.get("hash", "GENESIS"))
        except Exception:
            self._seq = 0
            self._prev_hash = "GENESIS"

    def record(
        self,
        event_type: str,
        mode: str = "",
        gesture: str = "",
        infer_ms: float = 0.0,
        detail: str = "",
    ) -> Dict[str, Any]:
        """Append one hash-chained event entry to the mission blackbox log."""
        with self._lock:
            if infer_ms > 0.0:
                self._latencies.append(float(infer_ms))
            payload: Dict[str, Any] = {
                "seq": self._seq,
                "ts": datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                "event_type": event_type,
                "mode": mode,
                "gesture": gesture,
                "infer_ms": round(float(infer_ms), 3),
                "detail": detail[:280],
                "prev_hash": self._prev_hash,
            }
            digest = _canonical_entry_digest(payload)
            entry = dict(payload)
            entry["hash"] = digest

            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.log_path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, separators=(",", ":")) + "\n")

            self._seq += 1
            self._prev_hash = digest
            return entry

    def record_latency(self, infer_ms: float) -> None:
        if infer_ms > 0.0:
            with self._lock:
                self._latencies.append(float(infer_ms))

    def stats(self) -> Dict[str, float]:
        """Return rolling latency telemetry percentiles (p50, p95, max)."""
        with self._lock:
            if not self._latencies:
                return {"samples": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
            arr = np.asarray(self._latencies, dtype=np.float32)
            return {
                "samples": float(len(arr)),
                "p50_ms": float(np.percentile(arr, 50)),
                "p95_ms": float(np.percentile(arr, 95)),
                "max_ms": float(np.max(arr)),
            }

    def tail(self, n: int = 25) -> List[Dict[str, Any]]:
        with self._lock:
            if not self.log_path.exists():
                return []
            lines = [ln.strip() for ln in self.log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            out: List[Dict[str, Any]] = []
            for ln in lines[-max(1, n):]:
                try:
                    out.append(json.loads(ln))
                except Exception:
                    continue
            return out

    def verify_chain(self) -> Tuple[bool, int, str]:
        """Verify every entry hash and sequence link; detects tampering or line deletion."""
        with self._lock:
            if not self.log_path.exists():
                return True, 0, "Blackbox empty (0 entries)."
            lines = [ln.strip() for ln in self.log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if not lines:
                return True, 0, "Blackbox empty (0 entries)."

            expected_prev = "GENESIS"
            for expected_seq, ln in enumerate(lines):
                try:
                    obj = json.loads(ln)
                except Exception:
                    return False, expected_seq, f"Corrupt JSON at entry {expected_seq}"

                if int(obj.get("seq", -1)) != expected_seq or obj.get("prev_hash") != expected_prev:
                    return False, expected_seq, f"Broken chain link at seq {expected_seq}"

                body = {
                    "seq": obj["seq"],
                    "ts": obj["ts"],
                    "event_type": obj["event_type"],
                    "mode": obj["mode"],
                    "gesture": obj["gesture"],
                    "infer_ms": obj["infer_ms"],
                    "detail": obj["detail"],
                    "prev_hash": obj["prev_hash"],
                }
                expected_hash = _canonical_entry_digest(body)
                if obj.get("hash") != expected_hash:
                    return False, expected_seq, f"SHA-256 tamper mismatch at seq {expected_seq}"
                expected_prev = expected_hash

            return True, len(lines), f"SHA-256 chain INTACT ({len(lines)} entries verified)."


def extract_biometric_signature(hand: HandData) -> np.ndarray:
    """Extract a 10-dim pose-invariant palm & proximal bone-ratio biometric signature."""
    lms = hand.landmarks
    scale = max(hand.hand_scale, 1e-4)
    pairs = (
        (INDEX_MCP, PINKY_MCP),
        (INDEX_MCP, MIDDLE_MCP),
        (MIDDLE_MCP, RING_MCP),
        (RING_MCP, PINKY_MCP),
        (WRIST, INDEX_MCP),
        (WRIST, RING_MCP),
        (WRIST, PINKY_MCP),
        (INDEX_MCP, INDEX_PIP),
        (MIDDLE_MCP, MIDDLE_PIP),
        (RING_MCP, RING_PIP),
    )
    feats = [distance_2d(lms[a], lms[b]) / scale for a, b in pairs]
    return np.asarray(feats, dtype=np.float32)


class OperatorBiometricAuth:
    """Locks high-impact commands & Mission Control to an enrolled operator's hand proportions."""

    def __init__(self, profile_path: Path = BIO_PROFILE_FILE) -> None:
        self.profile_path = Path(profile_path)
        self._template: Optional[np.ndarray] = None
        self._max_dist: float = 0.55
        self.load()

    @property
    def is_enrolled(self) -> bool:
        return self._template is not None

    def load(self) -> None:
        if not self.profile_path.exists():
            self._template = None
            return
        try:
            data = json.loads(self.profile_path.read_text(encoding="utf-8"))
            tpl = data.get("template")
            if tpl:
                self._template = np.asarray(tpl, dtype=np.float32)
                self._max_dist = float(data.get("max_dist", 0.55))
        except Exception:
            self._template = None

    def enroll(self, hands: List[HandData]) -> np.ndarray:
        """Enroll operator hand bone geometry from sample frames and persist to disk."""
        if not hands:
            raise ValueError("Need at least 1 hand sample to enroll biometric signature.")
        sigs = np.stack([extract_biometric_signature(h) for h in hands], axis=0)
        mean_vec = np.mean(sigs, axis=0)
        spread = float(np.mean(np.std(sigs, axis=0))) if len(sigs) > 1 else 0.0
        self._template = mean_vec
        self._max_dist = max(0.38, min(0.75, 0.38 + spread * 2.5))
        self.profile_path.parent.mkdir(parents=True, exist_ok=True)
        self.profile_path.write_text(
            json.dumps(
                {
                    "template": [float(v) for v in mean_vec.tolist()],
                    "max_dist": self._max_dist,
                    "samples": len(hands),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        return mean_vec

    def clear_profile(self) -> None:
        self._template = None
        if self.profile_path.exists():
            self.profile_path.unlink()

    def verify(self, hand: HandData, max_dist_override: Optional[float] = None) -> Tuple[bool, float]:
        """Verify whether detected hand geometry matches the enrolled operator."""
        if self._template is None:
            return True, 0.0
        sig = extract_biometric_signature(hand)
        dist = float(np.linalg.norm(sig - self._template))
        limit = self._max_dist if max_dist_override is None else max_dist_override
        return dist <= limit, dist


class TwoKeyInterlock:
    """Multi-modal Human-in-the-Loop safety gate requiring gesture arming + voice/command confirmation."""

    def __init__(self, window_seconds: float = 4.0) -> None:
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._armed_until: float = 0.0
        self._armed_source: str = ""

    def arm(self, source: str = "GESTURE", now: Optional[float] = None) -> float:
        ts = time.monotonic() if now is None else now
        with self._lock:
            self._armed_until = ts + self.window_seconds
            self._armed_source = source
            return self.window_seconds

    def disarm(self) -> None:
        with self._lock:
            self._armed_until = 0.0
            self._armed_source = ""

    def is_armed(self, now: Optional[float] = None) -> bool:
        ts = time.monotonic() if now is None else now
        with self._lock:
            return ts <= self._armed_until

    def remaining_seconds(self, now: Optional[float] = None) -> float:
        ts = time.monotonic() if now is None else now
        with self._lock:
            return max(0.0, self._armed_until - ts)

    def consume_if_armed(self, action_label: str, now: Optional[float] = None) -> Tuple[bool, str]:
        """Require & consume an active gesture arm before executing a high-impact action."""
        ts = time.monotonic() if now is None else now
        with self._lock:
            if ts <= self._armed_until:
                src = self._armed_source or "GESTURE"
                self._armed_until = 0.0
                self._armed_source = ""
                return True, f"Two-Key authorized via {src}."
            return (
                False,
                f"Two-Key Interlock: Hold Tactical Arm salute (thumb+index+pinky) for 0.45s, then confirm '{action_label}' within {self.window_seconds:.0f}s.",
            )
