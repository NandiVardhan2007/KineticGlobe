# KineticGlobe

Real-time Python computer vision app that lets you hold, resize, and spin a 3D textured Earth globe in your hands over a live webcam feed.

## Project Structure

- `main.py` — Webcam capture loop, gesture state machine, momentum/friction physics, and HUD.
- `hand_tracker.py` — MediaPipe hand tracking (supports both `HandLandmarker` Tasks API and `mp.solutions.hands`), skeletal rendering, normalized pinch detection with hysteresis, and two-finger spin detection.
- `globe_renderer.py` — Fast vectorized NumPy spherical projection + `cv2.remap` with directional lighting, atmospheric limb glow, and anti-aliased alpha blending.
- `assets.py` — Automatically downloads and caches `assets/earth_atmos_2048.jpg` (from Three.js) and the MediaPipe `hand_landmarker.task` model on first run.
- `requirements.txt` — Python dependencies (`opencv-python`, `mediapipe`, `numpy`).

## Setup & Installation

1. Create and activate a virtual environment:

   **Windows (PowerShell):**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS / Linux:**
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   ```

2. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

3. Run KineticGlobe:

   ```bash
   python main.py
   ```

   On first run, the app automatically downloads `earth_atmos_2048.jpg` (and `hand_landmarker.task` if using the MediaPipe Tasks API) into `assets/`.

## Controls

- **Hold & Resize (Two-Hand Pinch):** Pinch thumb and index finger on both hands simultaneously. The globe centers between your hands and scales with the distance between them.
- **Spin (Two-Finger Swipe):** Raise your index and middle fingers (with ring and pinky curled) and swipe horizontally left or right. The globe spins with angular momentum and coasts to a stop via rotational friction.
- **Quit:** Press `q` or `Esc`.
