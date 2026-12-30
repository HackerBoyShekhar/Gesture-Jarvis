"""MediaPipe hand tracking, landmark geometry, and JARVIS HUD overlay."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, List, Optional, Sequence, Tuple

import cv2
import mediapipe as mp
import numpy as np


# MediaPipe landmark indices
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

FINGER_TIPS = (THUMB_TIP, INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP)
FINGER_PIPS = (THUMB_IP, INDEX_PIP, MIDDLE_PIP, RING_PIP, PINKY_PIP)

HAND_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
)


@dataclass
class HandData:
    """Processed landmarks and derived geometric features for a single detected hand."""

    landmarks: List[Tuple[float, float, float]]
    pixel_landmarks: List[Tuple[int, int]]
    handedness: str  # "Left" or "Right"
    fingers_up: Tuple[int, int, int, int, int]  # (thumb, index, middle, ring, pinky)
    palm_center: Tuple[float, float]
    hand_scale: float
    thumb_index_ratio: float
    thumb_pinky_ratio: float
    index_middle_ratio: float

    @property
    def total_fingers_up(self) -> int:
        return sum(self.fingers_up)

    @property
    def index_tip(self) -> Tuple[float, float]:
        lm = self.landmarks[INDEX_TIP]
        return (lm[0], lm[1])

    @property
    def thumb_tip(self) -> Tuple[float, float]:
        lm = self.landmarks[THUMB_TIP]
        return (lm[0], lm[1])

    @property
    def middle_tip(self) -> Tuple[float, float]:
        lm = self.landmarks[MIDDLE_TIP]
        return (lm[0], lm[1])


def distance_2d(p1: Sequence[float], p2: Sequence[float]) -> float:
    """Euclidean distance between two 2D points."""
    return math.hypot(p1[0] - p2[0], p1[1] - p2[1])


_NIGHT_LUT_CACHE: dict[float, np.ndarray] = {}


def preprocess_night_vision(bgr_frame: np.ndarray, gamma: float = 1.45) -> np.ndarray:
    """Enhance low-light / gloved / harsh-contrast frames via LAB CLAHE + gamma LUT."""
    if bgr_frame is None or bgr_frame.size == 0:
        return bgr_frame
    lab = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.8, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    enhanced = cv2.cvtColor(cv2.merge((l_eq, a_ch, b_ch)), cv2.COLOR_LAB2BGR)

    g = round(max(0.5, min(3.0, float(gamma))), 2)
    if abs(g - 1.0) > 0.04:
        lut = _NIGHT_LUT_CACHE.get(g)
        if lut is None:
            inv_g = 1.0 / g
            lut = np.clip(((np.arange(256, dtype=np.float32) / 255.0) ** inv_g) * 255.0, 0, 255).astype(np.uint8)
            _NIGHT_LUT_CACHE[g] = lut
        enhanced = cv2.LUT(enhanced, lut)
    return enhanced


def calibrate_glove_pinch(hands: List[HandData]) -> float:
    """Compute a robust gloved pinch start threshold from held closed-pinch hand samples."""
    if not hands:
        return 0.44
    ratios = sorted(h.thumb_index_ratio for h in hands)
    med = ratios[len(ratios) // 2]
    return round(max(0.35, min(0.56, med + 0.10)), 3)


def compute_hand_data(
    landmarks: List[Tuple[float, float, float]],
    frame_width: int,
    frame_height: int,
    handedness: str = "Right",
) -> HandData:
    """Compute pixel coordinates, finger states, and scale-normalized pinch ratios."""
    pixel_landmarks = [
        (int(lm[0] * frame_width), int(lm[1] * frame_height))
        for lm in landmarks
    ]

    wrist = landmarks[WRIST]
    middle_mcp = landmarks[MIDDLE_MCP]
    hand_scale = max(distance_2d(wrist, middle_mcp), 1e-4)

    # Thumb extension: compare distance from thumb tip to pinky MCP vs thumb IP to pinky MCP,
    # combined with horizontal offset check for robustness across hand rotations.
    pinky_mcp = landmarks[PINKY_MCP]
    index_mcp = landmarks[INDEX_MCP]
    thumb_tip = landmarks[THUMB_TIP]
    thumb_ip = landmarks[THUMB_IP]

    thumb_out_dist = distance_2d(thumb_tip, pinky_mcp) > distance_2d(thumb_ip, pinky_mcp) * 1.08
    if handedness == "Right":
        thumb_horiz = thumb_tip[0] < thumb_ip[0] - 0.01
    else:
        thumb_horiz = thumb_tip[0] > thumb_ip[0] + 0.01

    # Also verify thumb tip isn't tucked over the palm (distance from index MCP)
    thumb_away_from_index_mcp = distance_2d(thumb_tip, index_mcp) > hand_scale * 0.38
    thumb_up = 1 if ((thumb_out_dist or thumb_horiz) and thumb_away_from_index_mcp) else 0

    # Four fingers: tip is farther from wrist than PIP, and not pointing downward below wrist
    other_fingers: List[int] = []
    for tip_idx, pip_idx in zip(FINGER_TIPS[1:], FINGER_PIPS[1:]):
        tip = landmarks[tip_idx]
        pip = landmarks[pip_idx]
        radial_extended = distance_2d(tip, wrist) > distance_2d(pip, wrist) * 1.12
        not_downward = tip[1] < pip[1] - 0.008 or (
            distance_2d(tip, wrist) > distance_2d(pip, wrist) * 1.22 and tip[1] < wrist[1]
        )
        other_fingers.append(1 if (radial_extended and not_downward) else 0)

    fingers_up = (
        thumb_up,
        other_fingers[0],
        other_fingers[1],
        other_fingers[2],
        other_fingers[3],
    )

    # Palm center approximated as average of wrist + 4 MCP joints
    palm_indices = (WRIST, INDEX_MCP, MIDDLE_MCP, RING_MCP, PINKY_MCP)
    cx = sum(landmarks[i][0] for i in palm_indices) / len(palm_indices)
    cy = sum(landmarks[i][1] for i in palm_indices) / len(palm_indices)

    thumb_index_ratio = distance_2d(landmarks[THUMB_TIP], landmarks[INDEX_TIP]) / hand_scale
    thumb_pinky_ratio = distance_2d(landmarks[THUMB_TIP], landmarks[PINKY_TIP]) / hand_scale
    index_middle_ratio = distance_2d(landmarks[INDEX_TIP], landmarks[MIDDLE_TIP]) / hand_scale

    return HandData(
        landmarks=landmarks,
        pixel_landmarks=pixel_landmarks,
        handedness=handedness,
        fingers_up=fingers_up,
        palm_center=(cx, cy),
        hand_scale=hand_scale,
        thumb_index_ratio=thumb_index_ratio,
        thumb_pinky_ratio=thumb_pinky_ratio,
        index_middle_ratio=index_middle_ratio,
    )


class HandTracker:
    """MediaPipe Hands wrapper supporting both Tasks API (1.x) and legacy solutions API."""

    MODEL_URL = (
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/1/hand_landmarker.task"
    )

    def __init__(
        self,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.7,
        model_path: Optional[str] = None,
        night_vision: bool = False,
        night_gamma: float = 1.45,
        airgap_mode: bool = False,
    ) -> None:
        self._mode = "none"
        self._hands = None
        self._landmarker = None
        self._last_ts_ms = 0
        self.night_vision = night_vision
        self.night_gamma = night_gamma
        self.airgap_mode = airgap_mode

        if hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._mode = "solutions"
            self._mp_hands = mp.solutions.hands
            self._hands = self._mp_hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                model_complexity=1,
                min_detection_confidence=min_detection_confidence,
                min_tracking_confidence=min_tracking_confidence,
            )
            return

        # MediaPipe Tasks API (e.g. mediapipe >= 0.10.30 / 1.4.0)
        from pathlib import Path
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
        from config import BUNDLE_DIR, BASE_DIR

        default_model = BUNDLE_DIR / "models" / "hand_landmarker.task"
        if not default_model.exists():
            default_model = BASE_DIR / "models" / "hand_landmarker.task"
        resolved_model = Path(model_path) if model_path else default_model
        if not resolved_model.exists():
            if self.airgap_mode:
                raise RuntimeError("Air-gap mode blocks model download; bundle hand_landmarker.task locally.")
            resolved_model.parent.mkdir(parents=True, exist_ok=True)
            import requests
            resp = requests.get(self.MODEL_URL, timeout=30)
            resp.raise_for_status()
            resolved_model.write_bytes(resp.content)

        options = vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(resolved_model)),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence,
            min_hand_presence_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )
        self._landmarker = vision.HandLandmarker.create_from_options(options)
        self._mode = "tasks"

    def process(self, bgr_frame: np.ndarray) -> List[HandData]:
        """Detect hands in a BGR frame and return a list of HandData."""
        if bgr_frame is None or bgr_frame.size == 0:
            return []

        height, width = bgr_frame.shape[:2]
        src_frame = preprocess_night_vision(bgr_frame, gamma=self.night_gamma) if self.night_vision else bgr_frame
        rgb_frame = np.ascontiguousarray(cv2.cvtColor(src_frame, cv2.COLOR_BGR2RGB))
        hands_out: List[HandData] = []

        if self._mode == "solutions" and self._hands is not None:
            rgb_frame.flags.writeable = False
            results = self._hands.process(rgb_frame)
            rgb_frame.flags.writeable = True

            if not results.multi_hand_landmarks:
                return hands_out

            handedness_list = results.multi_handedness or []
            for idx, hand_lms in enumerate(results.multi_hand_landmarks):
                label = "Right"
                if idx < len(handedness_list) and handedness_list[idx].classification:
                    label = handedness_list[idx].classification[0].label
                coords = [(lm.x, lm.y, lm.z) for lm in hand_lms.landmark]
                hands_out.append(compute_hand_data(coords, width, height, handedness=label))

        elif self._mode == "tasks" and self._landmarker is not None:
            import time

            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
            ts_ms = max(self._last_ts_ms + 1, int(time.monotonic() * 1000))
            self._last_ts_ms = ts_ms
            results = self._landmarker.detect_for_video(mp_image, ts_ms)

            if not results.hand_landmarks:
                return hands_out

            handedness_list = results.handedness or []
            for idx, hand_lms in enumerate(results.hand_landmarks):
                label = "Right"
                if idx < len(handedness_list) and handedness_list[idx]:
                    label = handedness_list[idx][0].category_name or "Right"
                coords = [(lm.x, lm.y, lm.z) for lm in hand_lms]
                hands_out.append(compute_hand_data(coords, width, height, handedness=label))

        # Prefer Right hand first for single-hand control consistency
        hands_out.sort(key=lambda h: 0 if h.handedness == "Right" else 1)
        return hands_out

    def close(self) -> None:
        """Release MediaPipe resources."""
        if self._hands is not None:
            self._hands.close()
            self._hands = None
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None


def draw_hud_overlay(
    frame: np.ndarray,
    hands: List[HandData],
    frame_margin: float = 0.14,
    status_text: str = "READY",
    mode_text: str = "MOUSE",
    hold_progress: float = 0.0,
    fps: float = 0.0,
    show_landmarks: bool = True,
    dragging: bool = False,
    effects: Optional[Any] = None,
    gesture_name: str = "IDLE",
    action_triggered: Optional[str] = None,
    night_vision: bool = False,
) -> np.ndarray:
    """Render JARVIS-style sci-fi telemetry and animations onto the webcam frame."""
    h, w = frame.shape[:2]

    if effects is not None:
        effects.notify_result(
            gesture_name=gesture_name,
            action_triggered=action_triggered,
            hands=hands,
            frame_shape=(h, w),
        )
        effects.render(
            frame=frame,
            hands=hands,
            frame_margin=frame_margin,
            mode_text=mode_text,
            gesture_name=gesture_name,
            hold_progress=hold_progress,
            dragging=dragging,
        )
    else:
        mx = int(w * frame_margin)
        my = int(h * frame_margin)
        cv2.rectangle(frame, (mx, my), (w - mx, h - my), (210, 175, 45), 1)

    if show_landmarks:
        for hand in hands:
            pts = hand.pixel_landmarks
            color_line = (255, 215, 0) if hand.handedness == "Right" else (180, 130, 255)
            for a, b in HAND_CONNECTIONS:
                cv2.line(frame, pts[a], pts[b], color_line, 2, cv2.LINE_AA)
            for idx, pt in enumerate(pts):
                radius = 6 if idx in FINGER_TIPS else 3
                dot_color = (0, 255, 180) if idx in FINGER_TIPS else (255, 255, 255)
                cv2.circle(frame, pt, radius, dot_color, -1, cv2.LINE_AA)

            # Pinch indicator line between thumb and index tip
            t_pt = pts[THUMB_TIP]
            i_pt = pts[INDEX_TIP]
            pinch_color = (0, 255, 120) if dragging else (0, 200, 255)
            cv2.line(frame, t_pt, i_pt, pinch_color, 2, cv2.LINE_AA)

            # Hold progress arc around palm center
            if hold_progress > 0.02:
                cx = int(hand.palm_center[0] * w)
                cy = int(hand.palm_center[1] * h)
                end_angle = int(360 * min(max(hold_progress, 0.0), 1.0))
                cv2.ellipse(
                    frame,
                    (cx, cy),
                    (34, 34),
                    -90,
                    0,
                    end_angle,
                    (0, 255, 220),
                    4,
                    cv2.LINE_AA,
                )

        # Two-hand merge approach visual bridge when both hands have >= 3 fingers up
        if effects is None and len(hands) >= 2 and hands[0].total_fingers_up >= 3 and hands[1].total_fingers_up >= 3:
            p1 = (int(hands[0].palm_center[0] * w), int(hands[0].palm_center[1] * h))
            p2 = (int(hands[1].palm_center[0] * w), int(hands[1].palm_center[1] * h))
            cv2.line(frame, p1, p2, (0, 255, 220), 2, cv2.LINE_AA)
            mid = ((p1[0] + p2[0]) // 2, (p1[1] + p2[1]) // 2)
            label = "CLAP TO MERGE" if hold_progress < 0.08 else f"MERGE {int(hold_progress * 100)}%"
            cv2.putText(
                frame,
                label,
                (mid[0] - 58, mid[1] - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52,
                (0, 255, 220),
                2,
                cv2.LINE_AA,
            )

    # Top telemetry bar
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, 44), (16, 22, 32), -1)
    cv2.addWeighted(overlay, 0.72, frame, 0.28, 0, frame)

    mode_label = f"JARVIS // MODE: {mode_text}"
    cv2.putText(
        frame,
        mode_label,
        (14, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        (0, 235, 255),
        2,
        cv2.LINE_AA,
    )
    (mode_w, _), _ = cv2.getTextSize(mode_label, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    status_x = max(14 + mode_w + 22, int(w * 0.45))
    cv2.putText(
        frame,
        status_text[:40],
        (status_x, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.52,
        (220, 245, 255),
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"{fps:4.1f} FPS",
        (w - 105, 28),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.55,
        (120, 255, 160),
        1,
        cv2.LINE_AA,
    )
    if night_vision:
        cv2.putText(
            frame,
            "NVG // CLAHE ACTIVE",
            (14, h - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (80, 255, 130),
            1,
            cv2.LINE_AA,
        )
    return frame
