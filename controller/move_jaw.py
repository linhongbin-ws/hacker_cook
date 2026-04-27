"""将爪子（gripper）平滑张开或闭合。

--open   张开至 -200°
--close  闭合至    0°

用法::

    python3 ./controller/move_jaw.py --open
    python3 ./controller/move_jaw.py --close
    python3 ./controller/move_jaw.py --open --port /dev/ttyACM0 --duration 2.0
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
OPEN_DEG  = -200.0
CLOSE_DEG =    0.0


def move_jaw(
    target_angle: float,
    port: str = "/dev/ttyACM0",
    follower_id: str = "follower1",
    duration: float = 1.0,
) -> None:
    cfg = SeeedB601DMFollowerConfig(
        id=follower_id,
        port=port,
        can_adapter="damiao",
    )
    follower = SeeedB601DMFollower(cfg)

    print(f"[move_jaw] 连接从手 {port} ...")
    follower.connect(calibrate=False)

    obs = follower.get_observation()
    start = {j: obs.get(f"{j}.pos", 0.0) for j in JOINT_NAMES}
    print(f"[move_jaw] 爪子当前位置: {start['gripper']:.1f}°  目标: {target_angle:.1f}°")

    dt = 1.0 / RATE_HZ
    t0 = time.perf_counter()

    while True:
        elapsed = time.perf_counter() - t0
        alpha = min(elapsed / duration, 1.0)

        action = {f"{j}.pos": start[j] for j in JOINT_NAMES}
        action["gripper.pos"] = start["gripper"] + alpha * (target_angle - start["gripper"])
        follower.send_action(action)

        print(f"[move_jaw] 进度 {alpha * 100:.0f}%  gripper={action['gripper.pos']:.1f}°", end="\r")

        if alpha >= 1.0:
            break

        time.sleep(dt)

    print(f"\n[move_jaw] 爪子已到达 {target_angle:.1f}°。")
    follower.disconnect()
    print("[move_jaw] 完成。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="将爪子张开（--open）或闭合（--close）")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--open",  action="store_true", help=f"张开爪子至 {OPEN_DEG}°")
    group.add_argument("--close", action="store_true", help=f"闭合爪子至 {CLOSE_DEG}°")
    parser.add_argument("--port",     default="/dev/ttyACM0", help="从手串口（默认 /dev/ttyACM0）")
    parser.add_argument("--id",       default="follower1",    help="从手 ID（默认 follower1）")
    parser.add_argument("--duration", type=float, default=1.0, help="运动用时（秒，默认 1.0）")
    args = parser.parse_args()

    target = OPEN_DEG if args.open else CLOSE_DEG
    move_jaw(target, args.port, args.id, args.duration)
