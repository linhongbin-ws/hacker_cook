import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from controller.rebot_arm import RebotArm

arm = RebotArm(is_real=False, duration=3.0)
print("move_xyz_rpy(0.3, 0.0, 0.3, pitch=0.4)")
arm.move_xyz_rpy(0.3, 0.0, 0.3, pitch=0.4)

for i in range(10):
    print(f"[{i+1}] dmove_xyz_rpy(dx=0.05, dz=-0.02)")
    arm.dmove_xyz_rpy(dx=0.05, dz=-0.02)
    print(f"[{i+1}] dmove_xyz_rpy(dx=-0.05, dz=0.02)")
    arm.dmove_xyz_rpy(dx=-0.05, dz=0.02)

print("完成")
