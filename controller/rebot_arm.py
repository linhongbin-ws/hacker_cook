"""RebotArm — 机械臂移动控制封装。

is_real=True  驱动真实机械臂::

    with RebotArm(is_real=True) as arm:
        arm.move_xyz_rpy(0.3, 0.0, 0.3, pitch=0.4)
        arm.dmove_xyz_rpy(dx=0.05, dz=-0.02)

is_real=False  MeshCat 仿真（无需硬件）::

    arm = RebotArm(is_real=False)
    arm.move_xyz_rpy(0.3, 0.0, 0.3, pitch=0.4)
    arm.dmove_xyz_rpy(dx=0.05, dz=-0.02)
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reBotArm_control_py"))

import numpy as np
import pinocchio as pin

from reBotArm_control_py.actuator import RobotArm as _RobotArm
from reBotArm_control_py.controllers import ArmEndPos
from reBotArm_control_py.kinematics import compute_fk, load_robot_model

from controller.rebot_sim import RebotArmSim


class RebotArm:
    """7轴机械臂高层控制类。

    参数:
        is_real:    True → 驱动真实机械臂，False → MeshCat 仿真。
        duration:   默认运动时长（秒），<=0 时按末端移动距离自动估算。
        use_traj:   True → 轨迹平滑运动（默认），False → 即时 IK（无平滑，仅真实模式有效）。
    """

    def __init__(
        self,
        is_real: bool = True,
        duration: float = 2.0,
        use_traj: bool = True,
    ) -> None:
        self._is_real = is_real
        self._duration = duration
        self._use_traj = use_traj

        if is_real:
            self._hw_arm = _RobotArm()
            self._ctrl   = ArmEndPos(self._hw_arm)
            self._model  = load_robot_model()
            self._sim    = None
        else:
            self._hw_arm = None
            self._ctrl   = None
            self._model  = None
            self._sim    = RebotArmSim(duration=duration)

        self._passive_mode = False

    # ── 生命周期 ───────────────────────────────────────────────────────────

    def start(self) -> None:
        if self._is_real:
            self._ctrl.start()

    def start_passive(self, kd: float = 0.5) -> None:
        """被动拖动模式：MIT kp=0、kd=阻尼，电机有阻尼但无位置刚度，手可自由拖动。

        不发位置指令，仅维持阻尼力矩以防止电机在无负载时自由转动。
        录制结束后调用 stop() 断开连接（不回零）。
        """
        if not self._is_real:
            return
        hw = self._hw_arm
        n = hw.num_joints
        kd_arr = np.full(n, kd, dtype=np.float64)
        kp_arr = np.zeros(n, dtype=np.float64)
        zeros  = np.zeros(n, dtype=np.float64)

        hw.connect()
        hw.mode_mit(kp=kp_arr, kd=kd_arr)
        hw.enable()

        def _passive_cb(arm, dt):
            arm.mit(pos=zeros, vel=zeros, kp=kp_arr, kd=kd_arr, tau=zeros)

        hw.start_control_loop(_passive_cb)
        self._passive_mode = True
        print(f"[RebotArm] 被动模式启动（kd={kd}），手可拖动")

    def stop(self) -> None:
        if not self._is_real:
            return
        if self._passive_mode:
            self._hw_arm.disconnect()
            self._passive_mode = False
        else:
            self._ctrl.end()

    def __enter__(self) -> "RebotArm":
        self.start()
        return self

    def __exit__(self, *_) -> None:
        self.stop()

    # ── 状态查询 ───────────────────────────────────────────────────────────

    def get_pose(self) -> tuple[np.ndarray, np.ndarray]:
        """返回当前末端位姿 (pos, rpy)，单位：米 / 弧度。"""
        if not self._is_real:
            return self._sim.get_pose()
        q, _, _ = self._hw_arm.get_state()
        pos, rot, _ = compute_fk(self._model, q)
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
        """移动到绝对位置。

        roll/pitch/yaw 不传时保持当前姿态。
        返回 True 表示成功，False 表示 IK 未收敛。
        """
        if not self._is_real:
            return self._sim.move_xyz_rpy(x=x, y=y, z=z,
                                          roll=roll, pitch=pitch, yaw=yaw,
                                          duration=duration)

        if roll is None or pitch is None or yaw is None:
            _, cur_rpy = self.get_pose()
            roll  = float(cur_rpy[0]) if roll  is None else roll
            pitch = float(cur_rpy[1]) if pitch is None else pitch
            yaw   = float(cur_rpy[2]) if yaw   is None else yaw

        dur = duration if duration is not None else self._duration

        if self._use_traj:
            return self._ctrl.move_to_traj(x=x, y=y, z=z,
                                           roll=roll, pitch=pitch, yaw=yaw,
                                           duration=dur)
        else:
            return self._ctrl.move_to_ik(x=x, y=y, z=z,
                                         roll=roll, pitch=pitch, yaw=yaw)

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
        if not self._is_real:
            return self._sim.dmove_xyz_rpy(dx=dx, dy=dy, dz=dz,
                                           droll=droll, dpitch=dpitch, dyaw=dyaw,
                                           duration=duration)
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
        if not self._is_real:
            return self._sim.dmove_xyz_abs_rpy(dx=dx, dy=dy, dz=dz,
                                               roll=roll, pitch=pitch, yaw=yaw,
                                               duration=duration)
        q, _, _ = self._hw_arm.get_state()
        pos, rot, _ = compute_fk(self._model, q)
        d_world = rot @ np.array([dx, dy, dz])
        return self.move_xyz_rpy(
            x=float(pos[0]) + d_world[0],
            y=float(pos[1]) + d_world[1],
            z=float(pos[2]) + d_world[2],
            roll=roll, pitch=pitch, yaw=yaw,
            duration=duration,
        )
