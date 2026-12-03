"""MediaPipe hand tracking, skeletal drawing, and gesture detection."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import cv2
import mediapipe as mp
import numpy as np

from assets import ensure_hand_landmarker_model

# Standard 21-landmark MediaPipe hand skeletal connections
HAND_CONNECTIONS: tuple[tuple[int, int], ...] = (
    # Thumb
    (0, 1), (1, 2), (2, 3), (3, 4),
    # Index
    (0, 5), (5, 6), (6, 7), (7, 8),
    # Middle
    (0, 9), (9, 10), (10, 11), (11, 12),
    # Ring
    (0, 13), (13, 14), (14, 15), (15, 16),
    # Pinky
    (0, 17), (17, 18), (18, 19), (19, 20),
    # Palm
    (5, 9), (9, 13), (13, 17),
)


@dataclass
class HandObservation:
    """Processed hand landmarks and gesture features for a single detected hand."""

    label: str
    points_px: np.ndarray  # shape (21, 2), float32 pixel coordinates
    palm_size_px: float
    pinch_ratio: float
    is_pinching: bool
    pinch_pos_px: tuple[float, float]
    is_two_finger_spin: bool
    spin_pos_px: tuple[float, float]


def _dist(a: np.ndarray, b: np.ndarray) -> float:
    return float(math.hypot(float(a[0] - b[0]), float(a[1] - b[1])))


def detect_two_finger_pose(points_px: np.ndarray) -> bool:
    """Return True when index & middle fingers are raised and ring & pinky are curled."""
    wrist = points_px[0]
    index_up = _dist(points_px[8], wrist) > _dist(points_px[6], wrist) * 1.12
    middle_up = _dist(points_px[12], wrist) > _dist(points_px[10], wrist) * 1.12
    ring_curled = _dist(points_px[16], wrist) < _dist(points_px[14], wrist) * 1.05
    pinky_curled = _dist(points_px[20], wrist) < _dist(points_px[18], wrist) * 1.05
    return index_up and middle_up and ring_curled and pinky_curled


class HandTracker:
    """Tracks up to 2 hands using MediaPipe (Tasks HandLandmarker or Solutions API)."""

    def __init__(
        self,
        max_num_hands: int = 2,
        min_confidence: float = 0.6,
        pinch_enter_ratio: float = 0.30,
        pinch_release_ratio: float = 0.42,
    ) -> None:
        self.pinch_enter_ratio = pinch_enter_ratio
        self.pinch_release_ratio = pinch_release_ratio
        self._prev_pinch_by_label: dict[str, bool] = {}
        self._smoothed_ratio_by_label: dict[str, float] = {}
        self._last_timestamp_ms = 0

        self._use_tasks = False
        self._landmarker = None
        self._hands_solution = None

        if hasattr(mp, "tasks") and hasattr(mp.tasks, "vision"):
            model_path = ensure_hand_landmarker_model()
            base_opts = mp.tasks.BaseOptions(model_asset_path=str(model_path))
            options = mp.tasks.vision.HandLandmarkerOptions(
                base_options=base_opts,
                running_mode=mp.tasks.vision.RunningMode.VIDEO,
                num_hands=max_num_hands,
                min_hand_detection_confidence=min_confidence,
                min_hand_presence_confidence=min_confidence,
                min_tracking_confidence=min_confidence,
            )
            self._landmarker = mp.tasks.vision.HandLandmarker.create_from_options(options)
            self._use_tasks = True
        elif hasattr(mp, "solutions") and hasattr(mp.solutions, "hands"):
            self._hands_solution = mp.solutions.hands.Hands(
                static_image_mode=False,
                max_num_hands=max_num_hands,
                min_detection_confidence=min_confidence,
                min_tracking_confidence=min_confidence,
            )
        else:
            raise RuntimeError(
                "Unsupported MediaPipe installation: neither mp.tasks.vision nor "
                "mp.solutions.hands is available."
            )

    def process(self, bgr_frame: np.ndarray, timestamp_ms: int) -> list[HandObservation]:
        """Run hand landmark detection on a BGR frame and return gesture observations."""
        fh, fw = bgr_frame.shape[:2]
        rgb = cv2.cvtColor(bgr_frame, cv2.COLOR_BGR2RGB)

        raw_hands: list[tuple[str, Sequence[object]]] = []

        if self._use_tasks:
            ts = max(int(timestamp_ms), self._last_timestamp_ms + 1)
            self._last_timestamp_ms = ts
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            result = self._landmarker.detect_for_video(mp_image, ts)
            if result.hand_landmarks:
                for idx, lm_list in enumerate(result.hand_landmarks):
                    label = f"Hand{idx}"
                    if result.handedness and idx < len(result.handedness) and result.handedness[idx]:
                        label = result.handedness[idx][0].category_name or label
                    raw_hands.append((label, lm_list))
        else:
            result = self._hands_solution.process(rgb)
            if result.multi_hand_landmarks:
                for idx, lm_obj in enumerate(result.multi_hand_landmarks):
                    label = f"Hand{idx}"
                    if result.multi_handedness and idx < len(result.multi_handedness):
                        cls = result.multi_handedness[idx].classification
                        if cls:
                            label = cls[0].label or label
                    raw_hands.append((label, lm_obj.landmark))

        observations: list[HandObservation] = []
        seen_labels: set[str] = set()

        for idx, (label, landmarks) in enumerate(raw_hands):
            # Disambiguate if MediaPipe returns the same handedness twice
            key = label if label not in seen_labels else f"{label}_{idx}"
            seen_labels.add(key)

            pts = np.array(
                [[lm.x * fw, lm.y * fh] for lm in landmarks],
                dtype=np.float32,
            )

            palm_size = _dist(pts[0], pts[9])
            thumb_index_dist = _dist(pts[4], pts[8])
            raw_ratio = thumb_index_dist / max(palm_size, 1e-6)

            prev_ratio = self._smoothed_ratio_by_label.get(key, raw_ratio)
            smoothed_ratio = 0.55 * raw_ratio + 0.45 * prev_ratio
            self._smoothed_ratio_by_label[key] = smoothed_ratio

            was_pinching = self._prev_pinch_by_label.get(key, False)
            if was_pinching:
                is_pinching = smoothed_ratio <= self.pinch_release_ratio
            else:
                is_pinching = smoothed_ratio < self.pinch_enter_ratio
            self._prev_pinch_by_label[key] = is_pinching

            pinch_pos = (
                float((pts[4][0] + pts[8][0]) * 0.5),
                float((pts[4][1] + pts[8][1]) * 0.5),
            )

            two_finger = (not is_pinching) and detect_two_finger_pose(pts)
            spin_pos = (
                float((pts[8][0] + pts[12][0]) * 0.5),
                float((pts[8][1] + pts[12][1]) * 0.5),
            )

            observations.append(
                HandObservation(
                    label=key,
                    points_px=pts,
                    palm_size_px=palm_size,
                    pinch_ratio=smoothed_ratio,
                    is_pinching=is_pinching,
                    pinch_pos_px=pinch_pos,
                    is_two_finger_spin=two_finger,
                    spin_pos_px=spin_pos,
                )
            )

        # Clear stale hysteresis state for hands no longer present
        for stale in list(self._prev_pinch_by_label.keys()):
            if stale not in seen_labels:
                del self._prev_pinch_by_label[stale]
                self._smoothed_ratio_by_label.pop(stale, None)

        return observations

    @staticmethod
    def draw_hands(frame: np.ndarray, hands: Sequence[HandObservation]) -> None:
        """Draw the 21 hand landmarks, skeletal connections, and pinch indicators."""
        for hand in hands:
            pts = hand.points_px
            bone_color = (80, 220, 120) if hand.is_pinching else (200, 200, 200)
            if hand.is_two_finger_spin:
                bone_color = (255, 190, 60)

            for a, b in HAND_CONNECTIONS:
                p1 = (int(round(pts[a][0])), int(round(pts[a][1])))
                p2 = (int(round(pts[b][0])), int(round(pts[b][1])))
                cv2.line(frame, p1, p2, bone_color, 2, cv2.LINE_AA)

            for i in range(len(pts)):
                p = (int(round(pts[i][0])), int(round(pts[i][1])))
                is_tip = i in (4, 8, 12, 16, 20)
                radius = 5 if is_tip else 3
                color = (0, 255, 255) if (hand.is_pinching and i in (4, 8)) else (255, 255, 255)
                cv2.circle(frame, p, radius, color, -1, cv2.LINE_AA)
                cv2.circle(frame, p, radius, (30, 30, 30), 1, cv2.LINE_AA)

            if hand.is_pinching:
                px, py = int(round(hand.pinch_pos_px[0])), int(round(hand.pinch_pos_px[1]))
                cv2.circle(frame, (px, py), 10, (0, 230, 255), 2, cv2.LINE_AA)

    def close(self) -> None:
        if self._landmarker is not None:
            self._landmarker.close()
        if self._hands_solution is not None:
            self._hands_solution.close()
