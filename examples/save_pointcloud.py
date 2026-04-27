"""
Capture one RGBD point cloud from the Gemini2 and save it as a PLY file.

Usage:
  python examples/save_pointcloud.py
  python examples/save_pointcloud.py --depth-only
"""

import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import argparse
import time

import numpy as np
from plyfile import PlyData, PlyElement

from camera import Gemini2Camera

OUT_DIR = "point_clouds"


def save_depth_ply(points: np.ndarray, path: str) -> None:
    """Save (N,3) float32 XYZ array as a PLY file."""
    structured = np.array(
        [tuple(p) for p in points],
        dtype=[("x", "f4"), ("y", "f4"), ("z", "f4")],
    )
    PlyData([PlyElement.describe(structured, "vertex")], text=True).write(path)


def save_color_ply(points: np.ndarray, path: str) -> None:
    """Save (N,6) float32 XYZRGB array as a PLY file."""
    structured = np.array(
        [tuple(p) for p in points],
        dtype=[
            ("x", "f4"), ("y", "f4"), ("z", "f4"),
            ("red", "u1"), ("green", "u1"), ("blue", "u1"),
        ],
    )
    PlyData([PlyElement.describe(structured, "vertex")], text=True).write(path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--depth-only", action="store_true",
                        help="Save depth-only point cloud (no colour)")
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)
    ts = int(time.time())

    with Gemini2Camera(align_depth_to_color=True) as cam:
        print("Waiting for point cloud…")
        for _ in range(30):          # up to ~3 s of warm-up frames
            if args.depth_only:
                pts = cam.get_point_cloud()
            else:
                pts = cam.get_rgbd_point_cloud()

            if pts is not None and len(pts) > 0:
                break
        else:
            print("No point cloud received. Is the camera connected?")
            return

    if args.depth_only:
        path = os.path.join(OUT_DIR, f"depth_cloud_{ts}.ply")
        save_depth_ply(pts, path)
        print(f"Saved depth point cloud ({len(pts):,} points) → {path}")
    else:
        path = os.path.join(OUT_DIR, f"rgbd_cloud_{ts}.ply")
        save_color_ply(pts, path)
        print(f"Saved RGBD point cloud ({len(pts):,} points) → {path}")


if __name__ == "__main__":
    main()
