"""KineticGlobe: Hold, resize, and spin a 3D Earth globe over a live webcam feed."""

from __future__ import annotations

import math
import time

import cv2

from assets import ensure_earth_texture
from globe_renderer import GlobeRenderer
from hand_tracker import HandObservation, HandTracker


def _select_spin_hand(hands: list[HandObservation]) -> HandObservation | None:
    """Return the first hand performing the two-finger spin gesture."""
    for hand in hands:
        if hand.is_two_finger_spin:
            return hand
    return None


def _draw_hud(
    frame,
    fps: float,
    gesture_state: str,
    angular_vel: float,
) -> None:
    """Render a minimal, high-contrast HUD in the top-left corner."""
    deg_per_sec = math.degrees(angular_vel)
    lines = [
        f"FPS: {fps:5.1f}",
        f"Gesture: {gesture_state}",
        f"Spin: {deg_per_sec:+6.1f} deg/s",
    ]

    pad_x, pad_y = 14, 14
    box_w, box_h = 250, 84
    overlay = frame.copy()
    cv2.rectangle(overlay, (pad_x, pad_y), (pad_x + box_w, pad_y + box_h), (18, 18, 22), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0.0, frame)
    cv2.rectangle(frame, (pad_x, pad_y), (pad_x + box_w, pad_y + box_h), (70, 80, 95), 1)

    for idx, text in enumerate(lines):
        y = pad_y + 24 + idx * 24
        cv2.putText(
            frame,
            text,
            (pad_x + 12, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            (235, 240, 245),
            1,
            cv2.LINE_AA,
        )

    cv2.putText(
        frame,
        "Pinch x2: Hold & Resize | 2 Fingers: Spin | Q / Esc: Quit",
        (pad_x, frame.shape[0] - 16),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.5,
        (210, 220, 230),
        1,
        cv2.LINE_AA,
    )


def main() -> None:
    texture_path = ensure_earth_texture()
    renderer = GlobeRenderer(texture_path)
    tracker = HandTracker(max_num_hands=2)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        tracker.close()
        raise RuntimeError("Could not open webcam (VideoCapture(0)).")

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    ret, first_frame = cap.read()
    if not ret:
        cap.release()
        tracker.close()
        raise RuntimeError("Failed to read initial frame from webcam.")

    fh, fw = first_frame.shape[:2]
    cx = target_cx = fw * 0.5
    cy = target_cy = fh * 0.5
    radius = target_radius = min(fw, fh) * 0.22

    yaw_rad = 0.0
    angular_vel = 0.0  # rad/s
    friction = 1.65    # exponential damping rate (1/s)

    prev_spin_x: float | None = None
    prev_time = time.perf_counter()
    fps_ema = 30.0

    window_name = "KineticGlobe"
    cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now = time.perf_counter()
            dt = min(max(now - prev_time, 1e-4), 0.1)
            prev_time = now
            fps_ema = 0.9 * fps_ema + 0.1 * (1.0 / dt)

            # Mirror horizontally for natural interaction
            frame = cv2.flip(frame, 1)
            timestamp_ms = int(now * 1000)

            hands = tracker.process(frame, timestamp_ms)
            pinching_hands = [h for h in hands if h.is_pinching]

            gesture_state = "IDLE"

            # 1. Two-hand pinch: hold at midpoint and scale proportionally to pinch distance
            if len(pinching_hands) >= 2:
                p1 = pinching_hands[0].pinch_pos_px
                p2 = pinching_hands[1].pinch_pos_px
                target_cx = (p1[0] + p2[0]) * 0.5
                target_cy = (p1[1] + p2[1]) * 0.5
                pinch_dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
                max_r = min(fw, fh) * 0.45
                target_radius = max(35.0, min(max_r, pinch_dist * 0.42))
                gesture_state = "HOLD & RESIZE"
                prev_spin_x = None
            else:
                # 2. Two-finger spin gesture
                spin_hand = _select_spin_hand(hands)
                if spin_hand is not None:
                    cur_x = spin_hand.spin_pos_px[0]
                    if prev_spin_x is not None:
                        dx = cur_x - prev_spin_x
                        # Swipe left (dx < 0) -> negative angular_vel -> globe spins left
                        inst_vel = (dx / dt) / max(radius, 40.0) * 1.25
                        angular_vel = 0.45 * inst_vel + 0.55 * angular_vel
                    prev_spin_x = cur_x
                    gesture_state = "SPINNING"
                else:
                    prev_spin_x = None
                    # Apply rotational friction when not actively spinning
                    angular_vel *= math.exp(-friction * dt)
                    if abs(angular_vel) < 0.005:
                        angular_vel = 0.0
                    elif abs(angular_vel) > 0.01:
                        gesture_state = "COASTING"

            # Smoothly interpolate globe position & size across gesture transitions
            smooth = 1.0 - math.exp(-16.0 * dt)
            cx += (target_cx - cx) * smooth
            cy += (target_cy - cy) * smooth
            radius += (target_radius - radius) * smooth

            yaw_rad = (yaw_rad + angular_vel * dt) % (2.0 * math.pi)

            # Composite 3D globe, then draw hand skeleton & HUD on top
            renderer.render(frame, cx, cy, radius, yaw_rad)
            tracker.draw_hands(frame, hands)
            _draw_hud(frame, fps_ema, gesture_state, angular_vel)

            cv2.imshow(window_name, frame)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                break
            if cv2.getWindowProperty(window_name, cv2.WND_PROP_VISIBLE) < 1:
                break
    finally:
        cap.release()
        tracker.close()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
