"""Fast vectorized 3D textured sphere renderer using NumPy and cv2.remap."""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np


@dataclass(frozen=True)
class _SphereGeometry:
    radius: int
    size: int
    base_u: np.ndarray  # float32 (size, size)
    map_v: np.ndarray   # float32 (size, size)
    shade: np.ndarray   # float32 (size, size, 1)
    rim: np.ndarray     # float32 (size, size, 3)
    alpha: np.ndarray   # float32 (size, size, 1)


@lru_cache(maxsize=64)
def _build_sphere_geometry(radius: int, tex_w: int, tex_h: int) -> _SphereGeometry:
    """Precompute sphere projection maps, directional shading, and AA alpha mask."""
    radius = max(8, int(radius))
    pad = 2
    half = radius + pad
    size = half * 2 + 1

    coords = np.arange(-half, half + 1, dtype=np.float32)
    gx, gy = np.meshgrid(coords, coords)

    inv_r = 1.0 / float(radius)
    nx = gx * inv_r
    ny = gy * inv_r
    r2 = nx * nx + ny * ny
    dist_px = np.sqrt(r2) * float(radius)

    # Smooth 1.5px anti-aliased circular edge
    alpha_2d = np.clip((float(radius) + 0.75 - dist_px) / 1.5, 0.0, 1.0).astype(np.float32)

    nz = np.sqrt(np.maximum(0.0, 1.0 - r2)).astype(np.float32)

    # Spherical coordinates for equirectangular mapping
    # Screen y points down, so 3D +y (north) is -ny.
    phi = np.arcsin(np.clip(-ny, -1.0, 1.0))
    theta = np.arctan2(nx, nz)  # [-pi/2, pi/2] on visible hemisphere

    base_u = ((theta / (2.0 * math.pi)) % 1.0) * float(tex_w)
    map_v = np.clip((0.5 - phi / math.pi) * float(tex_h - 1), 0.0, float(tex_h - 1))

    # Directional key light from upper-left-front
    lx, ly, lz = -0.45, 0.42, 0.788
    ndotl = np.maximum(0.0, nx * lx + (-ny) * ly + nz * lz)
    shade_2d = (0.24 + 0.86 * ndotl).astype(np.float32)

    # Subtle atmospheric limb glow (BGR)
    fresnel = np.power(np.clip(1.0 - nz, 0.0, 1.0), 2.8) * (0.28 * (0.35 + 0.65 * ndotl))
    rim_color = np.array([255.0, 185.0, 95.0], dtype=np.float32)
    rim = fresnel[..., None] * rim_color

    return _SphereGeometry(
        radius=radius,
        size=size,
        base_u=base_u.astype(np.float32),
        map_v=map_v.astype(np.float32),
        shade=shade_2d[..., None],
        rim=rim.astype(np.float32),
        alpha=alpha_2d[..., None],
    )


class GlobeRenderer:
    """Renders a rotating 3D Earth sphere onto BGR video frames."""

    def __init__(self, texture_path: Path | str) -> None:
        tex = cv2.imread(str(texture_path), cv2.IMREAD_COLOR)
        if tex is None:
            raise FileNotFoundError(f"Could not load Earth texture from {texture_path}")
        self.texture = tex
        self.tex_h, self.tex_w = tex.shape[:2]

    def render(
        self,
        frame: np.ndarray,
        center_x: float,
        center_y: float,
        radius: float,
        yaw_rad: float,
    ) -> None:
        """Composite the shaded, anti-aliased 3D globe in-place onto ``frame``."""
        r_int = int(round(radius))
        if r_int < 8:
            return

        geom = _build_sphere_geometry(r_int, self.tex_w, self.tex_h)
        half = geom.size // 2
        cx = int(round(center_x))
        cy = int(round(center_y))

        fh, fw = frame.shape[:2]
        x0 = cx - half
        y0 = cy - half
        x1 = x0 + geom.size
        y1 = y0 + geom.size

        # Completely off-screen
        if x1 <= 0 or y1 <= 0 or x0 >= fw or y0 >= fh:
            return

        # Clip to frame boundaries
        fx0 = max(0, x0)
        fy0 = max(0, y0)
        fx1 = min(fw, x1)
        fy1 = min(fh, y1)

        gx0 = fx0 - x0
        gy0 = fy0 - y0
        gx1 = gx0 + (fx1 - fx0)
        gy1 = gy0 + (fy1 - fy0)

        # Rotate longitude by shifting u coordinate and wrapping
        yaw_px = ((yaw_rad / (2.0 * math.pi)) % 1.0) * float(self.tex_w)
        map_u = np.mod(geom.base_u[gy0:gy1, gx0:gx1] - yaw_px, float(self.tex_w)).astype(
            np.float32
        )
        map_v = geom.map_v[gy0:gy1, gx0:gx1]

        sampled = cv2.remap(
            self.texture,
            map_u,
            map_v,
            interpolation=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_WRAP,
        ).astype(np.float32)

        shade = geom.shade[gy0:gy1, gx0:gx1]
        rim = geom.rim[gy0:gy1, gx0:gx1]
        alpha = geom.alpha[gy0:gy1, gx0:gx1]

        shaded = np.clip(sampled * shade + rim, 0.0, 255.0)

        roi = frame[fy0:fy1, fx0:fx1]
        blended = shaded * alpha + roi.astype(np.float32) * (1.0 - alpha)
        roi[:] = np.clip(blended, 0.0, 255.0).astype(np.uint8)
