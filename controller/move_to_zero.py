"""将从手所有关节在指定时间内平滑回零位（线性插值轨迹）。

用法::

    python3 ./controller/move_to_zero.py
    python3 ./controller/move_to_zero.py --port /dev/ttyACM0 --duration 3.0
"""

from __future__ import annotations

import argparse
import time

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


def move_to_zero(
    port: str = "/dev/ttyACM0",
    follower_id: str = "follower1",
    duration: float = 3.0,
) -> None:
    cfg = SeeedB601DMFollowerConfig(
        id=follower_id,
        port=port,
        can_adapter="damiao",
    )
    follower = SeeedB601DMFollower(cfg)

    print(f"[move_to_zero] 连接从手 {port} ...")
    follower.connect(calibrate=False)

    # 读取当前位置作为插值起点
    obs = follower.get_observation()
    start = {j: obs.get(f"{j}.pos", 0.0) for j in JOINT_NAMES}
    print(f"[move_to_zero] 起始位置: { {j: f'{v:.1f}°' for j, v in start.items()} }")
    print(f"[move_to_zero] 开始运动，{duration:.1f}s 内回零位...")

    dt = 1.0 / RATE_HZ
    t0 = time.perf_counter()

    while True:
        elapsed = time.perf_counter() - t0
        alpha = min(elapsed / duration, 1.0)   # 0→1 线性插值系数

        action = {
            f"{j}.pos": start[j] * (1.0 - alpha)
            for j in JOINT_NAMES
        }
        follower.send_action(action)

        print(f"[move_to_zero] 进度 {alpha * 100:.0f}%", end="\r")

        if alpha >= 1.0:
            break

        time.sleep(dt)

    print("\n[move_to_zero] 已到达零位。")
    follower.disconnect()
    print("[move_to_zero] 完成。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将从手所有关节平滑回零位")
    parser.add_argument("--port",     default="/dev/ttyACM0", help="从手串口（默认 /dev/ttyACM0）")
    parser.add_argument("--id",       default="follower1",    help="从手 ID（默认 follower1）")
    parser.add_argument("--duration", type=float, default=3.0, help="回零用时（秒，默认 3.0）")
    args = parser.parse_args()

    move_to_zero(args.port, args.id, args.duration)
