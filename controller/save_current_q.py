"""保存从手当前关节位置到 npy 文件。

用法::

    python3 ./controller/save_current_q.py
    python3 ./controller/save_current_q.py --out data/my_pose.npy
"""

from __future__ import annotations

import argparse
from datetime import datetime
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


def save_current_q(
    port: str = "/dev/ttyACM0",
    follower_id: str = "follower1",
    out_path: str | None = None,
) -> Path:
    cfg = SeeedB601DMFollowerConfig(
        id=follower_id,
        port=port,
        can_adapter="damiao",
    )
    follower = SeeedB601DMFollower(cfg)

    print(f"[save_q] 连接从手 {port} ...")
    follower.connect(calibrate=False)

    obs = follower.get_observation()
    q = np.array([obs.get(f"{j}.pos", 0.0) for j in JOINT_NAMES], dtype=np.float64)

    follower.disconnect()

    if out_path is None:
        out_dir = Path(__file__).resolve().parents[1] / "data"
        out_dir.mkdir(exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_path = out_dir / f"q_{stamp}.npy"

    path = Path(out_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, q)

    print(f"[save_q] 关节位置（度）:")
    for name, val in zip(JOINT_NAMES, q):
        print(f"  {name:16s}: {val:+.2f}°")
    print(f"[save_q] 已保存 → {path}")
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="保存从手当前关节位置到 npy")
    parser.add_argument("--port", default="/dev/ttyACM0", help="从手串口（默认 /dev/ttyACM0）")
    parser.add_argument("--id",   default="follower1",    help="从手 ID（默认 follower1）")
    parser.add_argument("--out",  default=None,           help="输出路径（默认 data/q_TIMESTAMP.npy）")
    args = parser.parse_args()

    save_current_q(args.port, args.id, args.out)
