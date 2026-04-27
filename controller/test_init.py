import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from controller.rebot_arm import RebotArm

arm = RebotArm(is_real=False)

# 关节角度（从仿真内部状态读取）
q = arm._sim._q
print("初始关节角度 (deg):")
for i, v in enumerate(np.degrees(q)):
    print(f"  j{i+1}: {v:+.3f}")

# 末端笛卡尔位姿
pos, rpy = arm.get_pose()
print(f"\n末端位置 (m):  x={pos[0]:+.4f}  y={pos[1]:+.4f}  z={pos[2]:+.4f}")
print(f"末端姿态 (rad): r={rpy[0]:+.4f}  p={rpy[1]:+.4f}  y={rpy[2]:+.4f}")
print(f"末端姿态 (deg): r={np.degrees(rpy[0]):+.2f}  p={np.degrees(rpy[1]):+.2f}  y={np.degrees(rpy[2]):+.2f}")

print("\nMeshCat 已打开，按 Enter 退出...")
input()
