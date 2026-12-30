"""Self-trainable personal ML gesture recognizer using scikit-learn on 3D hand landmarks."""

from __future__ import annotations

import json
import pickle
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from config import MODELS_DIR
from hand_tracking import FINGER_TIPS, WRIST, HandData, distance_2d


CUSTOM_DATASET_FILE = MODELS_DIR / "custom_gestures.json"
CUSTOM_MODEL_FILE = MODELS_DIR / "custom_gestures.pkl"


def extract_landmark_features(hand: HandData) -> np.ndarray:
    """Build a 68-dim translation- and scale-invariant feature vector from 21 3D landmarks."""
    lms = hand.landmarks
    wx, wy, wz = lms[WRIST]
    scale = max(hand.hand_scale, 1e-4)

    feats: List[float] = []
    for x, y, z in lms:
        feats.append((x - wx) / scale)
        feats.append((y - wy) / scale)
        feats.append((z - wz) / scale)

    for tip_idx in FINGER_TIPS:
        feats.append(distance_2d(lms[tip_idx], lms[WRIST]) / scale)

    return np.asarray(feats, dtype=np.float32)


class CustomGestureClassifier:
    """Records user hand poses, trains an ML classifier, and dispatches mapped actions."""

    def __init__(
        self,
        dataset_path: Path = CUSTOM_DATASET_FILE,
        model_path: Path = CUSTOM_MODEL_FILE,
    ) -> None:
        self.dataset_path = Path(dataset_path)
        self.model_path = Path(model_path)
        self.gestures: Dict[str, Dict[str, Any]] = {}
        self._clf = None
        self._classes: List[str] = []
        self._centroids: Dict[str, np.ndarray] = {}
        self.load()

    def load(self) -> None:
        if self.dataset_path.exists():
            try:
                self.gestures = json.loads(self.dataset_path.read_text(encoding="utf-8"))
            except Exception:
                self.gestures = {}
        if self.model_path.exists():
            try:
                with self.model_path.open("rb") as fh:
                    payload = pickle.load(fh)
                self._clf = payload.get("clf")
                self._classes = payload.get("classes", [])
                self._centroids = payload.get("centroids", {})
            except Exception:
                self._clf = None

    def save(self) -> None:
        self.dataset_path.parent.mkdir(parents=True, exist_ok=True)
        self.dataset_path.write_text(json.dumps(self.gestures, indent=2), encoding="utf-8")
        if self._clf is not None:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            with self.model_path.open("wb") as fh:
                pickle.dump(
                    {"clf": self._clf, "classes": self._classes, "centroids": self._centroids},
                    fh,
                )
        elif self.model_path.exists():
            self.model_path.unlink()

    def add_gesture_samples(
        self,
        name: str,
        samples: List[np.ndarray],
        action_type: str = "command",
        action_arg: str = "",
    ) -> int:
        """Add captured feature vectors for a named custom gesture and retrain."""
        key = name.strip().upper()
        if not key or not samples:
            raise ValueError("Gesture name and non-empty samples are required.")
        entry = self.gestures.setdefault(
            key,
            {"action_type": action_type, "action_arg": action_arg, "samples": []},
        )
        entry["action_type"] = action_type
        entry["action_arg"] = action_arg
        entry["samples"].extend([s.tolist() for s in samples])
        entry["samples"] = entry["samples"][-120:]
        self.train()
        self.save()
        return len(entry["samples"])

    def delete_gesture(self, name: str) -> None:
        key = name.strip().upper()
        if key in self.gestures:
            del self.gestures[key]
            self.train()
            self.save()

    def train(self) -> int:
        """Train a distance-weighted k-NN classifier on saved custom gestures."""
        X_rows: List[List[float]] = []
        y_rows: List[str] = []
        centroids: Dict[str, np.ndarray] = {}

        for name, info in self.gestures.items():
            vecs = info.get("samples", [])
            if not vecs:
                continue
            arr = np.asarray(vecs, dtype=np.float32)
            centroids[name] = np.mean(arr, axis=0)
            for row in vecs:
                X_rows.append(row)
                y_rows.append(name)

        if not X_rows:
            self._clf = None
            self._classes = []
            self._centroids = {}
            return 0

        from sklearn.neighbors import KNeighborsClassifier

        X = np.asarray(X_rows, dtype=np.float32)
        y = np.asarray(y_rows)
        n_neighbors = min(3, len(X_rows))
        clf = KNeighborsClassifier(n_neighbors=n_neighbors, weights="distance")
        clf.fit(X, y)

        self._clf = clf
        self._classes = sorted(centroids.keys())
        self._centroids = centroids
        return len(self._classes)

    def predict(
        self,
        hand: HandData,
        max_centroid_dist: float = 2.6,
        min_confidence: float = 0.78,
    ) -> Optional[Tuple[str, float, str, str]]:
        """Predict custom gesture -> (name, confidence, action_type, action_arg) or None."""
        if self._clf is None or not self._centroids:
            return None

        feat = extract_landmark_features(hand)
        if len(self._centroids) == 1:
            only_name = next(iter(self._centroids))
            dist = float(np.linalg.norm(feat - self._centroids[only_name]))
            if dist > max_centroid_dist:
                return None
            conf = max(0.0, min(1.0, 1.0 - (dist / (max_centroid_dist * 1.4))))
            if conf < min_confidence:
                return None
            info = self.gestures[only_name]
            return only_name, conf, info.get("action_type", "command"), info.get("action_arg", "")

        probs = self._clf.predict_proba(feat.reshape(1, -1))[0]
        best_idx = int(np.argmax(probs))
        name = str(self._clf.classes_[best_idx])
        conf = float(probs[best_idx])
        dist = float(np.linalg.norm(feat - self._centroids[name]))
        if dist > max_centroid_dist or conf < min_confidence:
            return None
        info = self.gestures[name]
        return name, conf, info.get("action_type", "command"), info.get("action_arg", "")
