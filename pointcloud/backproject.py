"""
Back-project a masked RGBD frame into a coloured 3-D point cloud.

Uses the camera intrinsics from pyorbbecsdk (OBCameraIntrinsic):
  fx, fy  — focal lengths in pixels
  cx, cy  — principal point in pixels

The depth unit from Gemini2 is millimetres (after * depth_scale).
Output XYZ is also in millimetres by default.
"""

from __future__ import annotations

import numpy as np
from plyfile import PlyData, PlyElement


def masked_rgbd_to_pointcloud(
    color_bgr: np.ndarray,
    depth_m: np.ndarray,
    mask: np.ndarray,
    fx: float,
    fy: float,
    cx: float,
    cy: float,
    depth_scale: float = 1000.0,
) -> np.ndarray:
    """
    Back-project masked depth pixels into 3-D.

    Args:
        color_bgr:   uint8 HxWx3  BGR image.
        depth_m:     float32 HxW  depth in metres (from Gemini2Camera).
        mask:        bool HxW     True = pixels to include.
        fx, fy:      focal lengths (pixels).
        cx, cy:      principal point (pixels).
        depth_scale: multiply depth_m by this to get mm (default 1000).

    Returns:
        float32 (N, 6) array [X, Y, Z, R, G, B]
        XYZ in mm, RGB in [0, 255].
    """
    h, w = depth_m.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))  # pixel coords

    valid = mask.astype(bool) & (depth_m > 0)
    d = depth_m[valid] * depth_scale      # metres → mm

    X = (u[valid] - cx) * d / fx
    Y = (v[valid] - cy) * d / fy
    Z = d

    bgr = color_bgr[valid]               # (N,3) uint8
    R = bgr[:, 2].astype(np.float32)
    G = bgr[:, 1].astype(np.float32)
    B = bgr[:, 0].astype(np.float32)

    return np.stack([X, Y, Z, R, G, B], axis=1).astype(np.float32)


def save_ply(points: np.ndarray, path: str) -> None:
    """
    Save (N,6) XYZRGB float32 array as a PLY file.

    Args:
        points: (N,6) float32  [X, Y, Z, R, G, B]
        path:   output file path (e.g. 'output/water_bottle.ply')
    """
    structured = np.array(
        [tuple(p) for p in points],
        dtype=[
            ("x", "f4"), ("y", "f4"), ("z", "f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ],
    )
    PlyData([PlyElement.describe(structured, "vertex")], text=False).write(path)
    print(f"[pointcloud] saved {len(points):,} points → {path}")
