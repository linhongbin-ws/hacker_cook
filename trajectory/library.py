"""
TrajectoryLibrary — store, retrieve and generalise task demonstrations.

Library layout on disk:
    data/library/{task}/
        meta.json          # index of all demos + their target positions
        tele_xxx.npy       # original trajectory files (copied here)
        ...

Each demo entry in meta.json:
    {
        "file":       "tele_xxx.npy",
        "target_pos": [x, y, z],   # robot-base frame, metres
        "note":       "optional string"
    }

Data format of every .npy trajectory:
    float64 (N, 8)  —  [timestamp, j1, j2, j3, j4, j5, j6, gripper]
    All angles in radians.  Timestamp in seconds from start.

Workflow:
    lib = TrajectoryLibrary("pour_rice")
    lib.add("data/tele_xxx.npy", target_pos=np.array([0.30, 0.10, 0.05]))
    lib.save()

    lib = TrajectoryLibrary.load("pour_rice")
    demo = lib.knn_query(target_pos_new, k=1)[0]

    # Direct replay (no adaptation)
    replay_data = demo["traj"]

    # Adapted replay via DMP
    replay_data = lib.adapt_with_dmp(demo, target_pos_new)
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path
from typing import List

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "reBotArm_control_py"))

from reBotArm_control_py.kinematics import (
    compute_fk,
    compute_ik,
    load_robot_model,
)

from trajectory.dmp import DMP

_DEFAULT_ROOT = Path(__file__).resolve().parents[1] / "data" / "library"

N_ARM_JOINTS = 6   # arm DOFs (excludes gripper)
DMP_DT = 0.02      # 50 Hz


class TrajectoryLibrary:
    """Per-task demonstration library with KNN retrieval and DMP adaptation."""

    def __init__(self, task: str, root: str | Path = _DEFAULT_ROOT) -> None:
        self.task = task
        self.root = Path(root)
        self.task_dir = self.root / task
        self._demos: list[dict] = []  # [{file, target_pos, note}]

    # ── Persistence ───────────────────────────────────────────────────────────

    def add(
        self,
        traj_path: str | Path,
        target_pos: np.ndarray,
        note: str = "",
        copy_file: bool = True,
    ) -> None:
        """Register a trajectory with its target position.

        Args:
            traj_path:  Path to the .npy trajectory file.
            target_pos: (3,) end-effector / object position when recorded
                        (robot-base frame, metres).
            note:       Optional annotation string.
            copy_file:  Copy the file into the library directory (default True).
        """
        traj_path = Path(traj_path).resolve()
        self.task_dir.mkdir(parents=True, exist_ok=True)

        dest = self.task_dir / traj_path.name
        if copy_file and traj_path != dest:
            shutil.copy2(traj_path, dest)

        entry = {
            "file": dest.name,
            "target_pos": list(np.asarray(target_pos, dtype=float)),
            "note": note,
        }
        # Avoid duplicates
        if not any(d["file"] == dest.name for d in self._demos):
            self._demos.append(entry)
            print(f"[Library:{self.task}] added '{dest.name}'  target={target_pos}")

    def save(self) -> None:
        """Write meta.json."""
        self.task_dir.mkdir(parents=True, exist_ok=True)
        meta = {"task": self.task, "demos": self._demos}
        (self.task_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[Library:{self.task}] saved {len(self._demos)} demo(s) → {self.task_dir / 'meta.json'}")

    @classmethod
    def load(cls, task: str, root: str | Path = _DEFAULT_ROOT) -> "TrajectoryLibrary":
        """Load a library from disk."""
        lib = cls(task, root)
        meta_path = lib.task_dir / "meta.json"
        if not meta_path.exists():
            raise FileNotFoundError(f"Library not found: {meta_path}")
        meta = json.loads(meta_path.read_text())
        lib._demos = meta.get("demos", [])
        print(f"[Library:{task}] loaded {len(lib._demos)} demo(s) from {lib.task_dir}")
        return lib

    # ── Querying ──────────────────────────────────────────────────────────────

    def knn_query(
        self,
        target_pos: np.ndarray,
        k: int = 1,
    ) -> List[dict]:
        """Return the k nearest demos sorted by distance to target_pos.

        Returns:
            List of dicts with keys: traj (np.ndarray), target_pos (np.ndarray),
            dist (float), note (str), file (str).
        """
        if not self._demos:
            raise RuntimeError(f"Library '{self.task}' is empty")

        target_pos = np.asarray(target_pos, dtype=float)
        results = []
        for entry in self._demos:
            traj = self._load_traj(entry["file"])
            demo_tp = np.array(entry["target_pos"], dtype=float)
            dist = float(np.linalg.norm(target_pos - demo_tp))
            results.append({
                "traj": traj,
                "target_pos": demo_tp,
                "dist": dist,
                "note": entry.get("note", ""),
                "file": entry["file"],
            })

        results.sort(key=lambda r: r["dist"])
        top = results[:k]

        print(f"[Library:{self.task}] KNN (k={k}):")
        for i, r in enumerate(top):
            print(f"  #{i+1}  dist={r['dist']:.4f}m  '{r['file']}'  {r['note']}")
        return top

    # ── DMP adaptation ────────────────────────────────────────────────────────

    def adapt_with_dmp(
        self,
        demo: dict,
        target_pos_new: np.ndarray,
        n_basis: int = 25,
        dt: float = DMP_DT,
    ) -> np.ndarray:
        """Adapt the nearest demo to a new target position using DMP.

        Strategy:
            1. Compute FK of demo's last frame → demo EE goal + rotation.
            2. Shift EE goal by (target_pos_new − demo_target_pos).
            3. IK to get the adapted joint goal (arm DOFs).
            4. Fit DMP on the demo arm trajectory.
            5. Roll out from demo start to adapted goal (same duration).
            6. Resample gripper signal from the original demo.

        Args:
            demo:           Entry returned by knn_query().
            target_pos_new: (3,) new target in robot-base frame (metres).
            n_basis:        Number of DMP basis functions.
            dt:             Integration / output time step.

        Returns:
            (T, 8) float64 array [timestamp, j1..j6, gripper] — ready for ArmReplayer.
        """
        traj = demo["traj"]
        target_pos_demo = demo["target_pos"]
        target_pos_new = np.asarray(target_pos_new, dtype=float)

        timestamps = traj[:, 0]
        arm_q = traj[:, 1: N_ARM_JOINTS + 1].astype(float)  # (N, 6)
        gripper = traj[:, N_ARM_JOINTS + 1].astype(float)    # (N,)

        t_orig = timestamps - timestamps[0]
        duration = float(t_orig[-1])

        # 1. FK of the final demo frame
        model = load_robot_model()
        pos_goal, rot_goal, _ = compute_fk(model, arm_q[-1])

        # 2. Shift goal by task-space delta
        delta = target_pos_new - np.asarray(target_pos_demo, dtype=float)
        pos_goal_new = pos_goal + delta
        print(
            f"[DMP] goal shift: Δ=[{delta[0]:+.4f}, {delta[1]:+.4f}, {delta[2]:+.4f}] m  "
            f"→ new EE [{pos_goal_new[0]:+.4f}, {pos_goal_new[1]:+.4f}, {pos_goal_new[2]:+.4f}]"
        )

        # 3. IK for adapted joint goal
        ik_result = compute_ik(arm_q[-1].copy(), pos_goal_new, target_rot=rot_goal)
        if not ik_result.success:
            print(f"[DMP] IK warning: err={ik_result.error:.5f} (using best result anyway)")
        q_goal_new = ik_result.q.copy()  # (6,)

        # 4. Resample demo to uniform grid at dt
        t_grid = np.arange(0.0, duration + dt * 0.5, dt)
        arm_q_rs = np.column_stack([
            np.interp(t_grid, t_orig, arm_q[:, d]) for d in range(N_ARM_JOINTS)
        ])  # (T_rs, 6)

        dmp = DMP(n_dmps=N_ARM_JOINTS, n_basis=n_basis)
        dmp.fit(arm_q_rs, dt)

        # 5. Rollout with adapted goal (same start, same duration)
        arm_q_new = dmp.rollout(
            y0=arm_q_rs[0],
            goal=q_goal_new,
            tau=duration,
            dt=dt,
        )  # (T_new, 6)

        # 6. Resample gripper
        T_new = len(arm_q_new)
        t_new = np.linspace(0.0, duration, T_new)
        gripper_new = np.interp(t_new, t_orig, gripper)

        traj_new = np.column_stack([t_new, arm_q_new, gripper_new])
        print(
            f"[DMP] adapted trajectory: {len(arm_q)} → {T_new} frames  "
            f"({duration:.2f}s @ {1/dt:.0f} Hz)"
        )
        return traj_new

    # ── Internal ──────────────────────────────────────────────────────────────

    def _load_traj(self, filename: str) -> np.ndarray:
        path = self.task_dir / filename
        data = np.load(path)
        if data.ndim != 2 or data.shape[1] < N_ARM_JOINTS + 2:
            raise ValueError(
                f"{filename}: expected (N, ≥{N_ARM_JOINTS + 2}) array, got {data.shape}"
            )
        return data

    def __len__(self) -> int:
        return len(self._demos)

    def __repr__(self) -> str:
        return f"TrajectoryLibrary(task='{self.task}', n_demos={len(self)})"
