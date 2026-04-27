import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
from controller.rebot_arm import RebotArm
from reBotArm_control_py.kinematics import compute_fk
from reBotArm_control_py.kinematics.inverse_kinematics import IKParams

# ── IK 参数（在此调整） ────────────────────────────────────────────
IK_MAX_ITER  = 500
IK_TOLERANCE = 1e-4
IK_STEP_SIZE = 0.05
IK_DAMPING   = 1e-6
IK_RETRIES   = 16
# ──────────────────────────────────────────────────────────────────

arm = RebotArm(is_real=False)
sim = arm._sim

# 注入自定义 IK 参数
from reBotArm_control_py.kinematics.inverse_kinematics import solve_ik_with_retry
import controller.rebot_sim as _sim_mod
_sim_mod._IK_PARAMS  = IKParams(
    max_iter=IK_MAX_ITER,
    tolerance=IK_TOLERANCE,
    step_size=IK_STEP_SIZE,
    damping=IK_DAMPING,
)
_sim_mod._IK_RETRIES = IK_RETRIES

# 零位初始化
q_init = np.zeros(sim._model.nq)
sim._q = q_init
sim._viz.update(q_init)

_, rot_init, _ = compute_fk(sim._model, q_init)
pos, rpy = arm.get_pose()
print(f"IK 参数: max_iter={IK_MAX_ITER}  tol={IK_TOLERANCE}  step={IK_STEP_SIZE}  damp={IK_DAMPING}  retries={IK_RETRIES}")
print(f"初始末端位置 (m):  x={pos[0]:+.4f}  y={pos[1]:+.4f}  z={pos[2]:+.4f}")
print(f"初始末端姿态 (rad): r={rpy[0]:+.4f}  p={rpy[1]:+.4f}  y={rpy[2]:+.4f}")
print(f"末端 Z 轴 (世界系): {rot_init[:, 2].round(4).tolist()}  ← dz=0.1 将沿此方向移动")

pos_before = pos.copy()
input("\n按任意键继续...")

print("\ndmove_xyz_abs_rpy(dz=0.1, yaw=π/2)")
ok = arm.dmove_xyz_abs_rpy(dz=0.1, yaw=np.pi / 4)
input("\n按任意键继续...")
ok = arm.dmove_xyz_abs_rpy(dx=0.1, yaw=np.pi / 4)


pos, rpy = arm.get_pose()
delta = pos - pos_before
print(f"结果: {'成功' if ok else 'IK未收敛'}")
print(f"末端位置 (m):  x={pos[0]:+.4f}  y={pos[1]:+.4f}  z={pos[2]:+.4f}")
print(f"位置增量 (m):  Δx={delta[0]:+.4f}  Δy={delta[1]:+.4f}  Δz={delta[2]:+.4f}")
print(f"末端姿态 (rad): r={rpy[0]:+.4f}  p={rpy[1]:+.4f}  y={rpy[2]:+.4f}")

print("\n按 Enter 退出...")
input()
