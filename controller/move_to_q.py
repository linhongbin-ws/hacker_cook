"""将从手平滑移动到 npy 文件中保存的关节位置。

用法::

    python3 ./controller/move_to_q.py data/q_20240101_120000.npy
    python3 ./controller/move_to_q.py data/q_20240101_120000.npy --duration 5.0
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np
from lerobot_robot_seeed_b601 import SeeedB601DMFollower, SeeedB601DMFollowerConfig

JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
]

RATE_HZ = 50.0


def move_to_q(
    q_path: str,
    port: str = "/dev/ttyACM0",
    follower_id: str = "follower1",
    duration: float = 3.0,
) -> None:
    target = np.load(q_path)
    if target.shape != (len(JOINT_NAMES),):
        raise ValueError(f"npy shape 应为 ({len(JOINT_NAMES)},)，实际为 {target.shape}")

    print(f"[move_to_q] 目标位置（度）:")
    for name, val in zip(JOINT_NAMES, target):
        print(f"  {name:16s}: {val:+.2f}°")

    cfg = SeeedB601DMFollowerConfig(
        id=follower_id,
        port=port,
        can_adapter="damiao",
    )
    follower = SeeedB601DMFollower(cfg)

    print(f"[move_to_q] 连接从手 {port} ...")
    follower.connect(calibrate=False)

    obs = follower.get_observation()
    start = np.array([obs.get(f"{j}.pos", 0.0) for j in JOINT_NAMES], dtype=np.float64)

    print(f"[move_to_q] 开始运动，{duration:.1f}s 内到达目标...")
    dt = 1.0 / RATE_HZ
    t0 = time.perf_counter()

    while True:
        elapsed = time.perf_counter() - t0
        alpha = min(elapsed / duration, 1.0)

        interp = start + alpha * (target - start)
        action = {f"{j}.pos": float(interp[i]) for i, j in enumerate(JOINT_NAMES)}
        follower.send_action(action)

        print(f"[move_to_q] 进度 {alpha * 100:.0f}%", end="\r")

        if alpha >= 1.0:
            break

        time.sleep(dt)

    print("\n[move_to_q] 已到达目标位置。")
    follower.disconnect()
    print("[move_to_q] 完成。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将从手平滑移动到 npy 保存的关节位置")
    parser.add_argument("q_path",             help="npy 文件路径")
    parser.add_argument("--port",     default="/dev/ttyACM0", help="从手串口（默认 /dev/ttyACM0）")
    parser.add_argument("--id",       default="follower1",    help="从手 ID（默认 follower1）")
    parser.add_argument("--duration", type=float, default=3.0, help="运动用时（秒，默认 3.0）")
    args = parser.parse_args()

    move_to_q(args.q_path, args.port, args.id, args.duration)
