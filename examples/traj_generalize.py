"""
轨迹泛化：KNN 检索 → （可选）DMP 适配 → 机械臂复现

两种运行模式:

  [仅重播] 不指定 --use-dmp，直接复现与目标位置最近的示教:
      python examples/traj_generalize.py \\
          --task pour_rice --text "rice bowl"

  [DMP泛化] 将最近示教的末端目标位置迁移到新目标，再生成平滑轨迹:
      python examples/traj_generalize.py \\
          --task pour_rice --text "rice bowl" --use-dmp

  [手动目标] 不使用相机，直接给定基座系坐标:
      python examples/traj_generalize.py \\
          --task pour_rice --target 0.35 0.12 0.05 --use-dmp

  [仿真模式] 加 --sim 在 MeshCat 中可视化，无需真实硬件:
      python examples/traj_generalize.py \\
          --task pour_rice --text "rice bowl" --use-dmp --sim

  [预演] 只计算，不执行:
      python examples/traj_generalize.py \\
          --task pour_rice --text "rice bowl" --dry-run
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reBotArm_control_py"))

import numpy as np

from trajectory import TrajectoryLibrary

# ── Camera → Robot-base transform  (replace with your calibration) ───────────
T_CAM2BASE: np.ndarray = np.eye(4, dtype=np.float64)

N_ARM_JOINTS = 6


# ── Target position from camera ───────────────────────────────────────────────

def target_from_camera(text: str) -> np.ndarray:
    from camera import Gemini2Camera
    from segmentation import GroundedSAM
    from segmentation.mask_utils import apply_mask_to_rgbd
    from pointcloud import masked_rgbd_to_pointcloud

    print(f"[gen] loading GroundedSAM…")
    gsam = GroundedSAM()

    print(f"[gen] starting camera…")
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

    from segmentation.mask_utils import apply_mask_to_rgbd
    masked = apply_mask_to_rgbd(frame, mask)
    pts_cam = masked_rgbd_to_pointcloud(masked["color"], masked["depth_m"], mask, fx, fy, cx, cy)
    if len(pts_cam) == 0:
        raise RuntimeError("Mask has no valid depth points")

    xyz_m = pts_cam[:, :3] / 1000.0
    mean, std = xyz_m.mean(0), xyz_m.std(0)
    inlier = np.all(np.abs(xyz_m - mean) < 2.5 * std, axis=1)
    xyz_m = xyz_m[inlier] if inlier.sum() > 0 else xyz_m

    centroid_base = (T_CAM2BASE @ np.append(xyz_m.mean(0), 1.0))[:3]
    print(f"[gen] target centroid (base frame):  {centroid_base}")
    return centroid_base


# ── Replay ────────────────────────────────────────────────────────────────────

def replay_traj(traj: np.ndarray, arm, gripper, speed: float = 1.0) -> None:
    """Replay a (N, 8) trajectory [t, j1..j6, gripper] on the arm."""
    timestamps = traj[:, 0]
    positions = traj[:, 1:]  # (N, 7): arm joints + gripper
    n = len(timestamps)

    if arm._is_real:
        ctrl = arm._ctrl
        n_arm = len(ctrl._q_target)
        t0 = time.perf_counter()
        for i in range(n):
            ctrl._q_target[:] = positions[i, :n_arm]
            if gripper is not None:
                gripper.pos_vel(float(positions[i, n_arm]))
            if i < n - 1:
                next_t = timestamps[i + 1] / speed
                now = time.perf_counter() - t0
                sleep_t = next_t - now
                if sleep_t > 0:
                    time.sleep(sleep_t)
    else:
        sim = arm._sim
        times = timestamps / speed
        for i in range(n):
            sim._q = positions[i, :sim._q.shape[0]].copy()
            sim._viz.update(sim._q)
            if i < n - 1:
                sleep_t = times[i + 1] - times[i]
                if sleep_t > 0:
                    time.sleep(sleep_t)


# ── Main ──────────────────────────────────────────────────────────────────────

def run(args: argparse.Namespace) -> None:
    # 1. Get target position
    if args.target:
        target_pos = np.array(args.target, dtype=float)
        print(f"[gen] target (manual):  {target_pos}")
    elif args.text:
        target_pos = target_from_camera(args.text)
    else:
        target_pos = None
        print("[gen] no target given — will replay nearest demo without adaptation")

    # 2. Load library
    lib_root = args.lib_dir or "data/library"
    lib = TrajectoryLibrary.load(args.task, root=lib_root)

    # 3. KNN query
    if target_pos is not None:
        demos = lib.knn_query(target_pos, k=args.k)
    else:
        # No target: pick first (random baseline) or query with zero
        print("[gen] no target — using first demo in library")
        demos = lib.knn_query(np.zeros(3), k=1)

    best_demo = demos[0]
    print(f"[gen] selected demo: '{best_demo['file']}'  dist={best_demo['dist']:.4f}m")

    # 4. DMP adaptation or direct replay
    if args.use_dmp and target_pos is not None:
        print(f"[gen] running DMP adaptation…")
        traj = lib.adapt_with_dmp(best_demo, target_pos, n_basis=args.n_basis)
    else:
        if args.use_dmp and target_pos is None:
            print("[gen] --use-dmp requested but no target position — falling back to direct replay")
        traj = best_demo["traj"]

    print(
        f"[gen] trajectory: {len(traj)} frames  "
        f"duration={traj[-1, 0] - traj[0, 0]:.2f}s"
    )

    if args.dry_run:
        print("[gen] --dry-run: skipping execution")
        return

    # 5. Execute
    from controller.rebot_arm import RebotArm

    gripper = None
    arm = RebotArm(is_real=not args.sim, duration=2.0)

    if args.sim:
        arm.start()
    else:
        # Real arm: move to demo start first for safety, then replay
        if args.move_to_start:
            q_start = traj[0, 1: N_ARM_JOINTS + 1]
            print(f"[gen] moving arm to demo start…")
            from reBotArm_control_py.kinematics import compute_fk, load_robot_model
            model = load_robot_model()
            pos_start, rot_start, _ = compute_fk(model, q_start)
            import pinocchio as pin
            rpy_start = pin.rpy.matrixToRpy(rot_start)
            arm.start()
            arm.move_xyz_rpy(
                float(pos_start[0]), float(pos_start[1]), float(pos_start[2]),
                roll=float(rpy_start[0]), pitch=float(rpy_start[1]), yaw=float(rpy_start[2]),
                duration=3.0,
            )
        else:
            arm.start()

        # Init gripper
        try:
            from reBotArm_control_py.actuator import Gripper as _Gripper
            shared_ctrl = next(iter(arm._hw_arm._ctrl_map.values()))
            gripper = _Gripper(ctrl=shared_ctrl)
            gripper.mode_pos_vel()
            gripper.enable()
        except Exception as e:
            print(f"[gen] gripper init failed: {e}")

    print(f"[gen] replaying at speed={args.speed}x …")
    try:
        replay_traj(traj, arm, gripper, speed=args.speed)
    finally:
        if args.sim:
            arm.stop()
        else:
            arm.stop()
            if gripper is not None:
                try:
                    gripper.disconnect()
                except Exception:
                    pass

    print("[gen] done.")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="KNN trajectory retrieval + optional DMP generalisation")
    p.add_argument("--task",         required=True, help="Task name (must exist in library)")
    p.add_argument("--text",         help='Segment target from camera, e.g. "rice bowl"')
    p.add_argument("--target",       nargs=3, type=float, metavar=("X", "Y", "Z"),
                   help="Target position in robot-base frame (metres), bypasses camera")
    p.add_argument("--use-dmp",      action="store_true",
                   help="Adapt trajectory with DMP; without this flag the nearest demo is replayed directly")
    p.add_argument("--k",            type=int, default=1, help="Number of nearest demos to retrieve (default 1)")
    p.add_argument("--n-basis",      type=int, default=25, help="DMP basis functions (default 25)")
    p.add_argument("--sim",          action="store_true", help="MeshCat simulator (no hardware)")
    p.add_argument("--dry-run",      action="store_true", help="Plan only, do not execute")
    p.add_argument("--speed",        type=float, default=1.0, help="Replay speed multiplier (default 1.0)")
    p.add_argument("--move-to-start", action="store_true",
                   help="Move arm to demo start position before replaying (real arm only)")
    p.add_argument("--lib-dir",      default=None, help="Library root directory (default: data/library)")
    return p.parse_args()


if __name__ == "__main__":
    run(parse_args())
