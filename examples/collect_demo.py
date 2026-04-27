"""
将录制的轨迹文件添加到任务示教库（TrajectoryLibrary）。

目标位置获取方式（三选一）:
  --target  x y z        手动输入，机器人基座系（米）
  --text    <prompt>      从奥比中光相机 + GroundedSAM 自动获取
  --from-traj-end         以演示轨迹最后一帧的末端位置作为目标（无相机场合）

用法示例:
  # 从已有轨迹文件添加，手动指定目标
  python examples/collect_demo.py \\
      --task pour_rice \\
      --traj data/tele_20260426_110620.npy \\
      --target 0.30 0.10 0.05

  # 用相机自动获取目标位置
  python examples/collect_demo.py \\
      --task pour_rice \\
      --traj data/tele_20260426_110620.npy \\
      --text "rice bowl" \\
      --note "bowl at far left"

  # 把整个目录下所有 tele_*.npy 批量加入（手动输入同一目标）
  python examples/collect_demo.py \\
      --task pour_rice \\
      --traj-dir data/ \\
      --pattern "tele_2026*" \\
      --target 0.30 0.10 0.05
"""

from __future__ import annotations

import argparse
import glob
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import numpy as np

from trajectory import TrajectoryLibrary

# Camera / segmentation imports (loaded lazily — only when --text is used)
T_CAM2BASE: np.ndarray = np.eye(4, dtype=np.float64)  # REPLACE with your calibration


# ── Target-position helpers ──────────────────────────────────────────────────

def target_from_camera(text: str) -> np.ndarray:
    """Segment target object, back-project, compute centroid in base frame."""
    from camera import Gemini2Camera
    from segmentation import GroundedSAM
    from segmentation.mask_utils import apply_mask_to_rgbd
    from pointcloud import masked_rgbd_to_pointcloud

    print(f"[collect] loading GroundedSAM…")
    gsam = GroundedSAM()

    print(f"[collect] starting camera…")
    with Gemini2Camera(align_depth_to_color=True) as cam:
        param = cam._pipeline.get_camera_param()
        intr = param.rgb_intrinsic
        fx, fy, cx, cy = intr.fx, intr.fy, intr.cx, intr.cy

        for _ in range(10):
            frame = cam.get_rgbd_frame()
            if frame is not None:
                break
        if frame is None:
            raise RuntimeError("Camera: no frame received")

    result = gsam.predict(frame["color"], text)
    mask = result["best_mask"]
    if not mask.any():
        raise RuntimeError(f"Nothing found matching '{text}'")

    masked = apply_mask_to_rgbd(frame, mask)
    pts_cam = masked_rgbd_to_pointcloud(masked["color"], masked["depth_m"], mask, fx, fy, cx, cy)
    if len(pts_cam) == 0:
        raise RuntimeError("Mask has no valid depth points")

    xyz_m = pts_cam[:, :3] / 1000.0
    # Statistical outlier removal
    mean, std = xyz_m.mean(0), xyz_m.std(0)
    inlier = np.all(np.abs(xyz_m - mean) < 2.5 * std, axis=1)
    xyz_m = xyz_m[inlier] if inlier.sum() > 0 else xyz_m

    centroid_cam = np.append(xyz_m.mean(0), 1.0)
    centroid_base = (T_CAM2BASE @ centroid_cam)[:3]
    print(f"[collect] centroid (base):  {centroid_base}")
    return centroid_base


def target_from_traj_end(traj_path: Path) -> np.ndarray:
    """Compute FK of the last frame of the trajectory."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reBotArm_control_py"))
    from reBotArm_control_py.kinematics import compute_fk, load_robot_model

    data = np.load(traj_path)
    arm_q = data[-1, 1:7].astype(float)
    model = load_robot_model()
    pos, _, _ = compute_fk(model, arm_q)
    print(f"[collect] FK end-effector (base):  {pos}")
    return pos.copy()


# ── Main ─────────────────────────────────────────────────────────────────────

def add_one(lib: TrajectoryLibrary, traj_path: Path, args: argparse.Namespace) -> None:
    if args.target:
        target_pos = np.array(args.target, dtype=float)
    elif args.text:
        target_pos = target_from_camera(args.text)
    elif args.from_traj_end:
        target_pos = target_from_traj_end(traj_path)
    else:
        raise RuntimeError("Specify --target, --text, or --from-traj-end")

    lib.add(traj_path, target_pos=target_pos, note=args.note or "")


def run(args: argparse.Namespace) -> None:
    lib_path = args.lib_dir or None
    lib = (
        TrajectoryLibrary.load(args.task, root=lib_path)
        if (Path(lib_path or "data/library") / args.task / "meta.json").exists()
        else TrajectoryLibrary(args.task, root=lib_path or "data/library")
    )

    paths: list[Path] = []

    if args.traj:
        paths.append(Path(args.traj))

    if args.traj_dir:
        pattern = args.pattern or "*.npy"
        found = sorted(glob.glob(str(Path(args.traj_dir) / pattern)))
        if not found:
            print(f"[collect] no files matched '{pattern}' in {args.traj_dir}")
        paths.extend(Path(p) for p in found)

    if not paths:
        print("[collect] nothing to add — use --traj or --traj-dir")
        return

    for p in paths:
        print(f"\n[collect] ── {p.name} ──")
        try:
            add_one(lib, p, args)
        except Exception as e:
            print(f"[collect] SKIP {p.name}: {e}")

    lib.save()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Add demos to a task TrajectoryLibrary")
    p.add_argument("--task",         required=True, help="Task name (e.g. pour_rice)")
    p.add_argument("--traj",         help="Path to a single .npy trajectory file")
    p.add_argument("--traj-dir",     help="Directory to scan for trajectory files")
    p.add_argument("--pattern",      default="tele_*.npy", help="Glob pattern for --traj-dir (default: tele_*.npy)")
    p.add_argument("--target",       nargs=3, type=float, metavar=("X", "Y", "Z"),
                   help="Target position in robot-base frame (metres)")
    p.add_argument("--text",         help='Segment object from camera, e.g. "rice bowl"')
    p.add_argument("--from-traj-end", action="store_true",
                   help="Use FK of last trajectory frame as target position")
    p.add_argument("--note",         default="", help="Optional annotation")
    p.add_argument("--lib-dir",      default=None, help="Library root directory (default: data/library)")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
