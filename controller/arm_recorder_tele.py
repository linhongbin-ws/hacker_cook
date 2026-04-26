"""TeleArmRecorder — 遥操录制，基于 lerobot 框架。

主手（RebotArm102Leader）实时驱动从手（SeeedB601DMFollower），
录制从手实际关节位置，格式与 arm_recorder.py 一致（弧度，含爪子）。

录制::

    python3 ./controller/arm_recorder_tele.py \
        --leader-port /dev/ttyUSB0 \
        --follower-port /dev/ttyACM0

    # 自定义关节方向（默认与 lerobot-teleoperate 命令一致）
    python3 ./controller/arm_recorder_tele.py \
        --leader-port /dev/ttyUSB0 \
        --follower-port /dev/ttyACM0 \
        --joint-directions '{"shoulder_pan":-1,"shoulder_lift":-1,"elbow_flex":1,"wrist_flex":1,"wrist_yaw":1,"wrist_roll":-1,"gripper":-4}'

Ctrl-C 停止后自动保存至 data/tele_YYYYMMDD_HHMMSS.npy。

复现（与 arm_recorder.py 共用）::

    python3 ./controller/arm_recorder.py --real --replay data/tele_YYYYMMDD_HHMMSS.npy

数据格式:
    np.save 保存的 float64 二维数组，shape = (N, 1 + 7)。
    第 0 列为时间戳（秒），接着 6 列为手臂关节弧度，最后 1 列为爪子弧度。
    关节顺序：shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_yaw, wrist_roll, gripper。
"""

from __future__ import annotations

import json
import math
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

# 关节顺序（与 arm.yaml / arm_recorder.py 一致）
JOINT_NAMES = [
    "shoulder_pan",
    "shoulder_lift",
    "elbow_flex",
    "wrist_flex",
    "wrist_yaw",
    "wrist_roll",
    "gripper",
]

# 与 lerobot-teleoperate 命令默认值一致
DEFAULT_JOINT_DIRECTIONS = {
    "shoulder_pan":  -1,
    "shoulder_lift": -1,
    "elbow_flex":     1,
    "wrist_flex":     1,
    "wrist_yaw":      1,
    "wrist_roll":    -1,
    "gripper":       -4,
}


def _obs_to_rad(obs: dict) -> np.ndarray:
    """从 get_observation() 的 degree dict 中按 JOINT_NAMES 顺序提取弧度数组。"""
    return np.array(
        [math.radians(obs[f"{j}.pos"]) for j in JOINT_NAMES],
        dtype=np.float64,
    )


def record_tele(
    leader_port: str,
    follower_port: str,
    follower_id: str = "follower1",
    joint_directions: dict | None = None,
    rate: float = 50.0,
) -> Path:
    """运行遥操录制，Ctrl-C 停止后保存并返回文件路径。"""
    from lerobot_teleoperator_rebot_arm_102 import RebotArm102Leader, RebotArm102LeaderConfig
    from lerobot_robot_seeed_b601 import SeeedB601DMFollower, SeeedB601DMFollowerConfig

    if joint_directions is None:
        joint_directions = DEFAULT_JOINT_DIRECTIONS

    leader_cfg = RebotArm102LeaderConfig(
        port=leader_port,
        joint_directions=joint_directions,
    )
    follower_cfg = SeeedB601DMFollowerConfig(
        id=follower_id,
        port=follower_port,
        can_adapter="damiao",
    )

    leader   = RebotArm102Leader(leader_cfg)
    follower = SeeedB601DMFollower(follower_cfg)

    print("[TeleRecorder] 连接主手和从手...")
    leader.connect(calibrate=False)
    follower.connect(calibrate=True)
    print(f"[TeleRecorder] 开始录制（{rate} Hz），按 Ctrl-C 停止")

    timestamps: list[float] = []
    positions:  list[np.ndarray] = []
    stop = False

    def _on_sigint(sig, frame):
        nonlocal stop
        print("\n[TeleRecorder] Ctrl-C，正在停止...")
        stop = True

    signal.signal(signal.SIGINT, _on_sigint)

    dt = 1.0 / rate
    t0 = time.perf_counter()

    while not stop:
        loop_start = time.perf_counter()

        action = leader.get_action()
        follower.send_action(action)
        obs    = follower.get_observation()
        # print(f"[gripper] cmd={action.get('gripper.pos', float('nan')):+.1f}°  obs={obs.get('gripper.pos', float('nan')):+.1f}°")

        t = loop_start - t0
        timestamps.append(t)
        positions.append(_obs_to_rad(obs))

        elapsed  = time.perf_counter() - loop_start
        sleep_t  = dt - elapsed
        if sleep_t > 0:
            time.sleep(sleep_t)

    print(f"[TeleRecorder] 停止，共采集 {len(timestamps)} 帧")

    leader.disconnect()
    follower.disconnect()

    # 保存
    out_dir = Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    path  = out_dir / f"tele_{stamp}.npy"

    ts  = np.array(timestamps, dtype=np.float64)
    pos = np.array(positions,  dtype=np.float64)
    data = np.hstack([ts[:, None], pos])
    np.save(path, data)

    dur = ts[-1] - ts[0] if len(ts) > 1 else 0.0
    print(
        f"[TeleRecorder] 已保存 {len(timestamps)} 帧 "
        f"（时长 {dur:.2f}s，{pos.shape[1]} 列）→ {path}"
    )
    return path


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="遥操录制：主手驱动从手，录制从手轨迹")
    parser.add_argument("--leader-port",   default="/dev/ttyUSB0",  help="主手串口（默认 /dev/ttyUSB0）")
    parser.add_argument("--follower-port", default="/dev/ttyACM0",  help="从手串口（默认 /dev/ttyACM0）")
    parser.add_argument("--follower-id",   default="follower1",     help="从手标定文件 ID（默认 follower1）")
    parser.add_argument("--rate",          type=float, default=50.0, help="采样频率 Hz（默认 50）")
    parser.add_argument(
        "--joint-directions",
        type=json.loads,
        default=None,
        metavar="JSON",
        help='关节方向 JSON，例如 \'{"shoulder_pan":-1,...}\'，默认与 lerobot-teleoperate 一致',
    )
    args = parser.parse_args()

    record_tele(
        leader_port=args.leader_port,
        follower_port=args.follower_port,
        follower_id=args.follower_id,
        joint_directions=args.joint_directions,
        rate=args.rate,
    )
