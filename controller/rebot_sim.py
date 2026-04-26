"""RebotArmSim — 机械臂 MeshCat 仿真，无需真实硬件。

用法::

    from controller.rebot_sim import RebotArmSim

    arm = RebotArmSim()
    arm.move_xyz_rpy(0.3, 0.0, 0.3, roll=0, pitch=0.4, yaw=0)
    arm.dmove_xyz_rpy(dx=0.05, dz=-0.02)
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reBotArm_control_py"))

import numpy as np
import pinocchio as pin

from reBotArm_control_py.kinematics import (
    compute_fk,
    load_robot_model,
    get_end_effector_frame_id,
    pos_rot_to_se3,
)
from reBotArm_control_py.kinematics.inverse_kinematics import solve_ik_with_retry, IKParams
from reBotArm_control_py.trajectory import (
    plan_cartesian_geodesic_trajectory,
    track_trajectory,
    TrajProfile,
    TrajPlanParams,
    IKParams as ClikIKParams,
)
from example.sim.visualizer import Visualizer

_IK_PARAMS   = IKParams(max_iter=500, tolerance=1e-4, step_size=0.3, damping=1e-6)
_IK_RETRIES  = 16
_CLIK_PARAMS = ClikIKParams(max_iter=200, tolerance=1e-4, damping=1e-6, step_size=0.8)


class RebotArmSim:
    """7轴机械臂 MeshCat 仿真类，接口与 RebotArm 完全一致。

    参数:
        duration:  默认运动时长（秒），<=0 时按末端移动距离自动估算。
        dt:        动画帧间隔（秒），默认 1/50 s。
    """

    def __init__(self, duration: float = 2.0, dt: float = 1.0 / 50.0) -> None:
        self._duration = duration
        self._dt = dt
        self._model = load_robot_model()
        self._data = self._model.createData()
        self._end_frame_id = get_end_effector_frame_id(self._model)
        self._q = pin.neutral(self._model).copy()
        self._viz = Visualizer()
        self._viz.update(self._q)

    # ── 状态查询 ───────────────────────────────────────────────────────────

    def get_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """返回当前末端位姿 (pos, rpy)，单位：米 / 弧度。"""
        pos, rot, _ = compute_fk(self._model, self._q)
        rpy = pin.rpy.matrixToRpy(rot)
        return np.array(pos), np.array(rpy)

    # ── 绝对位置 ───────────────────────────────────────────────────────────

    def move_xyz_rpy(
        self,
        x: float,
        y: float,
        z: float,
        roll: float | None = None,
        pitch: float | None = None,
        yaw: float | None = None,
        duration: float | None = None,
    ) -> bool:
        """移动到绝对位置并在 MeshCat 中播放轨迹动画。

        roll/pitch/yaw 不传时保持当前姿态。
        返回 True 表示成功，False 表示 IK 未收敛。
        """
        if roll is None or pitch is None or yaw is None:
            _, cur_rpy = self.get_pose()
            roll  = float(cur_rpy[0]) if roll  is None else roll
            pitch = float(cur_rpy[1]) if pitch is None else pitch
            yaw   = float(cur_rpy[2]) if yaw   is None else yaw

        T_target  = pos_rot_to_se3(np.array([x, y, z]), roll=roll, pitch=pitch, yaw=yaw)
        ik_result = solve_ik_with_retry(self._model, self._data, self._end_frame_id,
                                        T_target, self._q.copy(), _IK_PARAMS, max_retries=_IK_RETRIES)
        if not ik_result.success:
            print(f"[RebotArmSim] IK 未收敛  err={ik_result.error:.3e}")
            return False

        q_end   = ik_result.q
        T_start = compute_fk(self._model, self._q)[2]
        T_end   = compute_fk(self._model, q_end)[2]

        dur = duration if duration is not None else self._duration
        if dur <= 0:
            dist = float(np.linalg.norm(np.array([x, y, z]) - T_start[:3, 3]))
            dur = max(1.0, dist / 0.1)

        traj_params = TrajPlanParams(dt=self._dt, profile=TrajProfile.MIN_JERK)
        cart_result = plan_cartesian_geodesic_trajectory(T_start, T_end, dur, traj_params)
        joint_traj  = track_trajectory(
            self._model, self._end_frame_id,
            cart_result.trajectory, self._q, _CLIK_PARAMS, null_gain=0.1,
        )
        if not joint_traj:
            print("[RebotArmSim] 轨迹为空")
            return False

        ref_pts = cart_result.trajectory.points()
        ref_positions = [
            pt.pose.translation.tolist() if hasattr(pt.pose, "translation")
            else pt.pose[:3, 3].tolist()
            for pt in ref_pts
        ]
        ee_positions = []
        for pt in joint_traj:
            _, _, T = compute_fk(self._model, pt.q)
            ee_positions.append(T[:3, 3].tolist())

        self._viz.clear_paths()
        self._viz.draw_ref_path(ref_positions)
        times   = [pt.time for pt in joint_traj]
        visited: list = []
        for i, pt in enumerate(joint_traj):
            self._q = pt.q.copy()
            self._viz.update(pt.q)
            if i < len(ee_positions):
                visited.append(ee_positions[i])
                self._viz.draw_actual_path(visited)
            if i < len(times) - 1:
                time.sleep(max(0.002, times[i + 1] - times[i]))
        return True

    # ── 相对位置 ───────────────────────────────────────────────────────────

    def dmove_xyz_rpy(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        droll: float = 0.0,
        dpitch: float = 0.0,
        dyaw: float = 0.0,
        duration: float | None = None,
    ) -> bool:
        """XYZ/RPY 均为相对当前末端的增量移动（世界坐标系）。"""
        pos, rpy = self.get_pose()
        return self.move_xyz_rpy(
            x=float(pos[0]) + dx,
            y=float(pos[1]) + dy,
            z=float(pos[2]) + dz,
            roll=float(rpy[0])  + droll,
            pitch=float(rpy[1]) + dpitch,
            yaw=float(rpy[2])   + dyaw,
            duration=duration,
        )

    def dmove_xyz_abs_rpy(
        self,
        dx: float = 0.0,
        dy: float = 0.0,
        dz: float = 0.0,
        roll: float = 0.0,
        pitch: float = 0.0,
        yaw: float = 0.0,
        duration: float | None = None,
    ) -> bool:
        """XYZ 增量走末端坐标系，RPY 使用绝对姿态。

        dx/dy/dz 在末端坐标系下描述，自动转换到世界坐标系。
        roll/pitch/yaw 为绝对目标姿态，默认 0.0。
        """
        pos, rot, _ = compute_fk(self._model, self._q)
        d_world = rot @ np.array([dx, dy, dz])
        return self.move_xyz_rpy(
            x=float(pos[0]) + d_world[0],
            y=float(pos[1]) + d_world[1],
            z=float(pos[2]) + d_world[2],
            roll=roll, pitch=pitch, yaw=yaw,
            duration=duration,
        )
