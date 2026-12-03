"""Asset downloading and local caching utilities for KineticGlobe."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

ASSETS_DIR = Path(__file__).resolve().parent / "assets"

EARTH_TEXTURE_URL = (
    "https://raw.githubusercontent.com/mrdoob/three.js/dev/examples/"
    "textures/planets/earth_atmos_2048.jpg"
)
EARTH_TEXTURE_PATH = ASSETS_DIR / "earth_atmos_2048.jpg"

HAND_LANDMARKER_URL = (
    "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
    "hand_landmarker/float16/1/hand_landmarker.task"
)
HAND_LANDMARKER_PATH = ASSETS_DIR / "hand_landmarker.task"


def _download_file(url: str, dest: Path, label: str) -> Path:
    """Download a file to ``dest`` atomically if it does not already exist."""
    if dest.exists() and dest.stat().st_size > 0:
        return dest

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest.with_suffix(dest.suffix + ".part")

    print(f"[KineticGlobe] Downloading {label} from {url} ...")
    req = urllib.request.Request(
        url,
        headers={"User-Agent": "KineticGlobe/1.0"},
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp, open(tmp_path, "wb") as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)
        os.replace(tmp_path, dest)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    print(f"[KineticGlobe] Cached {label} at {dest}")
    return dest


def ensure_earth_texture() -> Path:
    """Return path to cached equirectangular Earth texture, downloading if needed."""
    return _download_file(EARTH_TEXTURE_URL, EARTH_TEXTURE_PATH, "Earth texture")


def ensure_hand_landmarker_model() -> Path:
    """Return path to cached MediaPipe hand_landmarker.task model, downloading if needed."""
    return _download_file(
        HAND_LANDMARKER_URL, HAND_LANDMARKER_PATH, "MediaPipe HandLandmarker model"
    )
