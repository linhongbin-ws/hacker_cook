import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from controller.rebot_arm import RebotArm

arm = RebotArm(is_real=False)

print("目标位姿:")
print(f"  位置 (m):  x=+0.2603  y=+0.0000  z=+0.1917")
print(f"  姿态 (rad): r=π/2  p=0  y=0")

arm.move_xyz_rpy(0.2603, 0.0, 0.1917, roll=0, pitch=0.0, yaw=np.pi/4)

pos, rpy = arm.get_pose()
print(f"\n实际末端位置 (m):  x={pos[0]:+.4f}  y={pos[1]:+.4f}  z={pos[2]:+.4f}")
print(f"实际末端姿态 (rad): r={rpy[0]:+.4f}  p={rpy[1]:+.4f}  y={rpy[2]:+.4f}")

print("\n按 Enter 退出...")
input()
