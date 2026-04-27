"""一键失能所有电机。

直接通过 motorbridge 发送 disable_all，不会触发使能或标定流程。

用法::

    python3 ./controller/disable_motors.py
    python3 ./controller/disable_motors.py --port /dev/ttyACM0
"""

from __future__ import annotations

import argparse
import time

from motorbridge import Controller

MOTOR_CAN_IDS: dict[str, tuple[int, int, str]] = {
    "shoulder_pan":  (0x01, 0x11, "4340P"),
    "shoulder_lift": (0x02, 0x12, "4340P"),
    "elbow_flex":    (0x03, 0x13, "4340P"),
    "wrist_flex":    (0x04, 0x14, "4310"),
    "wrist_yaw":     (0x05, 0x15, "4310"),
    "wrist_roll":    (0x06, 0x16, "4310"),
    "gripper":       (0x07, 0x17, "4310"),
}


def disable_all(port: str = "/dev/ttyACM0", baud: int = 921600) -> None:
    print(f"[disable] 连接 {port} ...")
    bus = Controller.from_dm_serial(port, baud)

    for name, (send_id, recv_id, model) in MOTOR_CAN_IDS.items():
        bus.add_damiao_motor(send_id, recv_id, model)

    print("[disable] 发送 disable_all ...")
    bus.disable_all()
    time.sleep(0.3)

    bus.close()
    print("[disable] 所有电机已失能，连接已关闭。")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="一键失能所有电机")
    parser.add_argument("--port", default="/dev/ttyACM0", help="从手串口（默认 /dev/ttyACM0）")
    parser.add_argument("--baud", type=int, default=921600, help="波特率（默认 921600）")
    args = parser.parse_args()

    disable_all(args.port, args.baud)
