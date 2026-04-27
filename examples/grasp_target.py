"""
Prompt-based grasp: text prompt → segment → point cloud → centroid → arm move.

Camera (Orbbec Gemini2, head-mounted) → GroundedSAM → 3-D centroid in robot-base
frame → RebotArm IK move.

Usage:
  # Dry run — compute centroid only, do not move arm
  python examples/grasp_target.py --text "rice bowl handle" --dry-run

  # MeshCat simulator
  python examples/grasp_target.py --text "rice bowl handle" --sim

  # Real arm
  python examples/grasp_target.py --text "rice bowl handle"
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from camera import Gemini2Camera
from segmentation import GroundedSAM
from segmentation.mask_utils import apply_mask_to_rgbd
from pointcloud import masked_rgbd_to_pointcloud
from controller.rebot_arm import RebotArm

# ── Camera → Robot-base rigid transform  ────────────────────────────────────
# Fill in your hand-eye calibration result here.
# Convention: p_base = T_CAM2BASE @ p_cam  (homogeneous coordinates)
# Units: the translation column is in metres.
T_CAM2BASE: np.ndarray = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)  # <-- REPLACE WITH YOUR CALIBRATION RESULT


# ── Helpers ──────────────────────────────────────────────────────────────────


def _get_intrinsics(pipeline) -> tuple[float, float, float, float]:
    p = pipeline.get_camera_param()
    i = p.rgb_intrinsic
    return i.fx, i.fy, i.cx, i.cy


def _cam_to_base(pts_cam_mm: np.ndarray) -> np.ndarray:
    """Transform (N, 6) XYZRGB from camera frame (mm) → robot-base frame (m)."""
    xyz_m = pts_cam_mm[:, :3] / 1000.0
    ones = np.ones((len(xyz_m), 1), dtype=np.float64)
    xyz_h = np.hstack([xyz_m, ones])                    # (N, 4)
    xyz_base = (T_CAM2BASE @ xyz_h.T).T[:, :3]         # (N, 3)
    return np.hstack([xyz_base.astype(np.float32), pts_cam_mm[:, 3:]])


def _centroid(pts_xyzrgb: np.ndarray) -> np.ndarray:
    """Mean XYZ after removing 2.5-sigma statistical outliers."""
    xyz = pts_xyzrgb[:, :3]
    if len(xyz) > 10:
        mean = xyz.mean(axis=0)
        std = xyz.std(axis=0)
        inlier = np.all(np.abs(xyz - mean) < 2.5 * std, axis=1)
        if inlier.sum() > 0:
            xyz = xyz[inlier]
    return xyz.mean(axis=0)


# ── Capture + segment ─────────────────────────────────────────────────────────


def _capture_and_segment(cam: Gemini2Camera, gsam: GroundedSAM, text: str):
    """
    Returns (pts_cam_mm, pts_base) or raises RuntimeError.

    pts_cam_mm : (N, 6) float32  XYZRGB in camera frame, XYZ in mm
    pts_base   : (N, 6) float32  XYZRGB in robot-base frame, XYZ in m
    """
    fx, fy, cx, cy = _get_intrinsics(cam._pipeline)

    # Warm-up: skip a few frames so exposure stabilises
    for _ in range(10):
        frame = cam.get_rgbd_frame()
        if frame is not None:
            break
    if frame is None:
        raise RuntimeError("No frame received from camera")

    result = gsam.predict(frame["color"], text)
    mask = result["best_mask"]

    if not mask.any():
        raise RuntimeError(f"Nothing found matching '{text}'")

    print(f"[grasp] mask: {mask.sum():,} pixels  "
          f"({len(result['boxes'])} detection(s))")

    masked = apply_mask_to_rgbd(frame, mask)
    pts_cam = masked_rgbd_to_pointcloud(
        masked["color"], masked["depth_m"], mask, fx, fy, cx, cy
    )

    if len(pts_cam) == 0:
        raise RuntimeError("Mask has no valid depth points")

    pts_base = _cam_to_base(pts_cam)
    return pts_cam, pts_base


# ── Main ─────────────────────────────────────────────────────────────────────


def run(args: argparse.Namespace) -> None:
    print("[grasp] loading GroundedSAM…")
    gsam = GroundedSAM()

    print("[grasp] starting camera…")
    with Gemini2Camera(align_depth_to_color=True) as cam:
        print(f"[grasp] segmenting: '{args.text}'")
        try:
            pts_cam, pts_base = _capture_and_segment(cam, gsam, args.text)
        except RuntimeError as e:
            print(f"[grasp] ERROR: {e}")
            return

    centroid_cam = _centroid(pts_cam)
    centroid_base = _centroid(pts_base)

    print(
        f"[grasp] centroid (camera frame, mm): "
        f"x={centroid_cam[0]:+.1f}  y={centroid_cam[1]:+.1f}  z={centroid_cam[2]:+.1f}"
    )
    print(
        f"[grasp] centroid (base frame,   m):  "
        f"x={centroid_base[0]:+.4f}  y={centroid_base[1]:+.4f}  z={centroid_base[2]:+.4f}"
    )

    if args.dry_run:
        print("[grasp] --dry-run: skipping arm movement")
        return

    target_x = float(centroid_base[0]) + args.offset_x
    target_y = float(centroid_base[1]) + args.offset_y
    target_z = float(centroid_base[2]) + args.offset_z

    print(
        f"[grasp] target (with offset):  "
        f"x={target_x:+.4f}  y={target_y:+.4f}  z={target_z:+.4f}  (m)"
    )
    print(f"[grasp] end-effector pitch: {args.pitch:.3f} rad")

    print("[grasp] moving arm…")
    with RebotArm(is_real=not args.sim, duration=args.duration) as arm:
        ok = arm.move_xyz_rpy(
            x=target_x,
            y=target_y,
            z=target_z,
            pitch=args.pitch,
        )
    if ok:
        print("[grasp] done — arm reached target")
    else:
        print("[grasp] WARNING: IK did not converge for this target pose")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Text-prompted grasp: segment → centroid → arm move"
    )
    p.add_argument("--text", required=True, help='Segmentation prompt, e.g. "rice bowl handle"')
    p.add_argument("--sim", action="store_true", help="Use MeshCat simulator (no real hardware)")
    p.add_argument("--dry-run", action="store_true", help="Compute centroid only, skip arm move")
    p.add_argument("--pitch", type=float, default=0.0, help="End-effector pitch in radians (default 0)")
    p.add_argument("--duration", type=float, default=3.0, help="Arm trajectory duration in seconds")
    p.add_argument("--offset-x", type=float, default=0.0, help="X offset added to centroid (m)")
    p.add_argument("--offset-y", type=float, default=0.0, help="Y offset added to centroid (m)")
    p.add_argument("--offset-z", type=float, default=0.0, help="Z offset added to centroid (m)")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
