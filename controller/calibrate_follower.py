"""强制重新标定从手（SeeedB601DMFollower）。

用法::

    python3 ./controller/calibrate_follower.py
    python3 ./controller/calibrate_follower.py --port /dev/ttyACM0 --id follower1
"""

from __future__ import annotations

import argparse

from lerobot_robot_seeed_b601 import SeeedB601DMFollower, SeeedB601DMFollowerConfig


def calibrate(port: str = "/dev/ttyACM0", follower_id: str = "follower1") -> None:
    cfg = SeeedB601DMFollowerConfig(
        id=follower_id,
        port=port,
        can_adapter="damiao",
    )
    follower = SeeedB601DMFollower(cfg)

    # 清除已有标定，强制进入标定流程
    follower.calibration = {}

    print(f"[calibrate] 连接从手 {port} ...")
    follower.connect(calibrate=True)

    print("[calibrate] 标定完成，断开连接。")
    follower.disconnect()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="强制重新标定从手")
    parser.add_argument("--port", default="/dev/ttyACM0", help="从手串口（默认 /dev/ttyACM0）")
    parser.add_argument("--id",   default="follower1",    help="从手 ID（默认 follower1）")
    args = parser.parse_args()

    calibrate(args.port, args.id)
