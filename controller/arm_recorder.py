"""ArmRecorder / ArmReplayer — 机械臂关节轨迹录制与复现（含爪子）。

录制::

    with RebotArm(is_real=True) as arm:
        rec = ArmRecorder(arm, gripper, rate=50.0)
        rec.start()
        # ... 手动操作机械臂 ...
        rec.stop()
        rec.save("traj_20260426.npy")

复现::

    with RebotArm(is_real=True) as arm:
        ArmReplayer(arm, gripper).replay("traj.npy")

    # 0.5 倍速慢放
    with RebotArm(is_real=True) as arm:
        ArmReplayer(arm, gripper).replay("traj.npy", speed=0.5)

文件格式:
    np.save 保存的 float64 二维数组，shape = (N, 1 + n_arm_joints + 1)。
    第 0 列为相对起始时刻的时间戳（秒），接着 n_arm 列为手臂关节角度，最后一列为爪子位置（弧度）。
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import numpy as np


class ArmRecorder:
    """以固定频率在后台线程中采样关节位置，保存为 .npy 文件。

    参数:
        arm:     RebotArm 实例（is_real=True 或 False 均可）。
        rate:    采样频率（Hz），默认 50 Hz。
        gripper: Gripper 实例，每帧末尾追加爪子位置。
    """

    def __init__(self, arm, gripper, rate: float = 50.0) -> None:
        self._arm = arm
        self._rate = rate
        self._gripper = gripper
        self._timestamps: list[float] = []
        self._positions: list[np.ndarray] = []
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()

    # ── 控制 ───────────────────────────────────────────────────────────────

    def start(self) -> None:
        """开始后台录制线程。"""
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError("录制已在进行，请先调用 stop()")
        self._timestamps.clear()
        self._positions.clear()
        self._stop_event.clear()
        self._thread = threading.Thread(
            target=self._record_loop, name="arm-recorder", daemon=True
        )
        self._thread.start()
        print(f"[ArmRecorder] 开始录制（{self._rate} Hz，含爪子）")

    def stop(self) -> None:
        """停止录制并等待线程退出。"""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join()
        print(f"[ArmRecorder] 停止录制，已采集 {len(self._timestamps)} 帧")

    # ── 保存 ───────────────────────────────────────────────────────────────

    def save(self, path: str | Path) -> Path:
        """将录制数据保存为 .npy 文件。"""
        path = Path(path)
        if path.suffix.lower() != ".npy":
            path = path.with_suffix(".npy")
        path.parent.mkdir(parents=True, exist_ok=True)

        if not self._timestamps:
            raise RuntimeError("没有录制数据，请先调用 start() / stop()")

        timestamps = np.array(self._timestamps, dtype=np.float64)
        positions = np.array(self._positions, dtype=np.float64)
        data = np.hstack([timestamps[:, None], positions])
        np.save(path, data)
        dur = timestamps[-1] - timestamps[0]
        print(
            f"[ArmRecorder] 已保存 {len(self._timestamps)} 帧 "
            f"（时长 {dur:.2f}s，{positions.shape[1]} 列）→ {path}"
        )
        return path

    # ── 便捷方法 ───────────────────────────────────────────────────────────

    def record(self, path: str | Path, duration: float | None = None) -> Path:
        self.start()
        if duration is not None:
            time.sleep(duration)
            self.stop()
            return self.save(path)
        return Path(path)

    # ── 属性 ───────────────────────────────────────────────────────────────

    @property
    def num_frames(self) -> int:
        return len(self._timestamps)

    # ── 内部 ───────────────────────────────────────────────────────────────

    def _read_joints(self) -> np.ndarray:
        """读取手臂关节角度并在末尾追加爪子位置。"""
        if self._arm._is_real:
            q, _, _ = self._arm._hw_arm.get_state()
        else:
            q = self._arm._sim._q.copy()
        g_pos = self._gripper.get_position(request=False)
        return np.append(q, g_pos)

    def _record_loop(self) -> None:
        dt = 1.0 / self._rate
        t0 = time.perf_counter()
        while not self._stop_event.is_set():
            loop_start = time.perf_counter()
            t = loop_start - t0
            q = self._read_joints()
            self._timestamps.append(t)
            self._positions.append(q.copy())
            elapsed = time.perf_counter() - loop_start
            sleep_t = dt - elapsed
            if sleep_t > 0:
                time.sleep(sleep_t)


class ArmReplayer:
    """加载 .npy 录制文件，驱动机械臂按原始时序复现运动。

    参数:
        arm:     RebotArm 实例，需已启动。
        gripper: Gripper 实例，复现时同步控制爪子。
    """

    def __init__(self, arm, gripper) -> None:
        self._arm = arm
        self._gripper = gripper

    # ── 静态工具 ───────────────────────────────────────────────────────────

    @staticmethod
    def load(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
        """加载 .npy 文件，返回 (timestamps, positions)。"""
        data = np.load(path)
        if data.ndim != 2 or data.shape[1] < 2:
            raise ValueError(f"文件格式不符：期望 (N, 1+n_joints)，实际 {data.shape}")
        return data[:, 0].copy(), data[:, 1:].copy()

    # ── 主接口 ─────────────────────────────────────────────────────────────

    def replay(self, path: str | Path, speed: float = 1.0) -> None:
        """按原始时序复现录制的运动。"""
        timestamps, positions = self.load(path)
        n = len(timestamps)
        if n == 0:
            print("[ArmReplayer] 录制为空，跳过")
            return

        duration = (timestamps[-1] - timestamps[0]) / speed
        print(
            f"[ArmReplayer] 开始复现 {n} 帧 "
            f"（原时长 {timestamps[-1]:.2f}s，回放 {duration:.2f}s，speed={speed}x）"
        )

        if self._arm._is_real:
            self._replay_real(timestamps, positions, speed)
        else:
            self._replay_sim(timestamps, positions, speed)

        print("[ArmReplayer] 复现完成")

    # ── 内部 ───────────────────────────────────────────────────────────────

    def _replay_real(
        self,
        timestamps: np.ndarray,
        positions: np.ndarray,
        speed: float,
    ) -> None:
        ctrl = self._arm._ctrl
        if ctrl is None or not ctrl._running:
            raise RuntimeError(
                "控制器未启动，请先通过 arm.start() 或 'with RebotArm() as arm' 启动"
            )

        n_arm = len(ctrl._q_target)
        t0 = time.perf_counter()
        n = len(timestamps)
        for i in range(n):
            ctrl._q_target[:] = positions[i, :n_arm]
            self._gripper.pos_vel(float(positions[i, n_arm]))

            if i < n - 1:
                next_t = timestamps[i + 1] / speed
                now = time.perf_counter() - t0
                sleep_t = next_t - now
                if sleep_t > 0.0:
                    time.sleep(sleep_t)

    def _replay_sim(
        self,
        timestamps: np.ndarray,
        positions: np.ndarray,
        speed: float,
    ) -> None:
        sim = self._arm._sim
        n = len(timestamps)
        times = timestamps / speed

        for i in range(n):
            sim._q = positions[i, :sim._q.shape[0]].copy()
            sim._viz.update(sim._q)

            if i < n - 1:
                sleep_t = times[i + 1] - times[i]
                if sleep_t > 0.0:
                    time.sleep(sleep_t)


# 仿真测试动作序列
_SIM_MOVES = [
    dict(x=0.30, y=0.00, z=0.30, pitch=0.4),
    dict(x=0.35, y=0.05, z=0.28, pitch=0.3),
    dict(x=0.32, y=-0.05, z=0.33, pitch=0.5),
    dict(x=0.30, y=0.00, z=0.30, pitch=0.4),
]


def _start_gripper_passive(arm, kd: float = 0.3):
    """初始化爪子并进入被动拖动模式，返回 Gripper 实例。

    复用手臂已打开的 Controller，避免重复打开串口。
    """
    from reBotArm_control_py.actuator import Gripper as _Gripper
    shared_ctrl = next(iter(arm._hw_arm._ctrl_map.values()))
    gripper = _Gripper(ctrl=shared_ctrl)
    gripper.mode_mit(kp=0.0, kd=kd)
    gripper.enable()
    gripper.start_control_loop(
        lambda g, dt: g.mit(0.0, 0.0, kp=0.0, kd=kd)
    )
    print(f"[Gripper] 被动模式启动（kd={kd}），手可拖动")
    return gripper


def main(is_real: bool = False) -> None:
    """直接运行录制。

    参数:
        is_real: True → 真实机械臂，Ctrl-C 停止后保存；False → 仿真。

    文件保存至 data/YYYYMMDD_HHMMSS.npy。
    """
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from controller.rebot_arm import RebotArm

    out_dir = Path(__file__).resolve().parents[1] / "data"
    out_dir.mkdir(exist_ok=True)

    arm = RebotArm(is_real=is_real)
    gripper = None

    if is_real:
        arm.start_passive()
        gripper = _start_gripper_passive(arm)

    rec = ArmRecorder(arm, gripper)

    def _save_and_exit(code: int = 0) -> None:
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        rec.save(out_dir / f"{stamp}.npy")
        if gripper is not None:
            gripper.disconnect()
        if is_real:
            arm.stop()
        sys.exit(code)

    if is_real:
        def _on_sigint(sig, frame):
            print("\n[main] Ctrl-C，正在停止...")
            rec.stop()
            _save_and_exit(0)

        signal.signal(signal.SIGINT, _on_sigint)
        rec.start()
        print("[main] 正在录制，按 Ctrl-C 停止...")
        signal.pause()
    else:
        rec.start()
        print(f"[main] 仿真录制开始，共 {len(_SIM_MOVES)} 个动作...")
        for i, kw in enumerate(_SIM_MOVES):
            print(f"[main] 动作 {i + 1}/{len(_SIM_MOVES)}: {kw}")
            arm.move_xyz_rpy(**kw, duration=2.0)
        rec.stop()
        _save_and_exit(0)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="机械臂关节轨迹录制 / 复现")
    parser.add_argument("--real", action="store_true", help="使用真实机械臂（默认仿真）")
    parser.add_argument("--replay", metavar="FILE", help="复现指定 .npy 文件")
    parser.add_argument("--speed", type=float, default=1.0, help="回放速度倍率（默认 1.0）")
    args = parser.parse_args()

    if args.replay:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        from controller.rebot_arm import RebotArm

        gripper = None
        arm = RebotArm(is_real=args.real)
        if args.real:
            arm.start()
            from reBotArm_control_py.actuator import Gripper as _Gripper
            shared_ctrl = next(iter(arm._hw_arm._ctrl_map.values()))
            gripper = _Gripper(ctrl=shared_ctrl)
            gripper.mode_pos_vel()
            gripper.enable()

        ArmReplayer(arm, gripper).replay(args.replay, speed=args.speed)
        os._exit(0)
    else:
        main(is_real=args.real)
