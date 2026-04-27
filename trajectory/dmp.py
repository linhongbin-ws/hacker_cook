"""
Discrete Dynamic Movement Primitive (DMP) — joint space.

Ijspeert et al. 2013 formulation with amplitude-scaled forcing term.

  Canonical:       τ ṡ = -αs s
  Transformation:  τ² ÿd = αz(βz(gd − yd) − τ ẏd) + fd(s)(gd − y0d)
  Forcing:         fd(s) = [Σi ψi(s) wi] / Σi ψi(s)  · s
  Basis:           ψi(s) = exp(−hi(s − ci)²)

Weights are learned by locally-weighted linear regression so that f(s)·(g−y0)
reproduces the demonstrated acceleration profile. Scaling by (g−y0) lets the
DMP adapt to new goals without retraining.
"""

from __future__ import annotations

import numpy as np


class DMP:
    """Multi-DOF discrete DMP.

    Args:
        n_dmps:   Number of degrees of freedom.
        n_basis:  Number of Gaussian basis functions.
        alpha_z:  Spring constant (critically-damped ⟹ β_z = α_z/4).
        alpha_s:  Canonical system decay rate.
    """

    def __init__(
        self,
        n_dmps: int,
        n_basis: int = 25,
        alpha_z: float = 25.0,
        alpha_s: float = 4.0,
    ) -> None:
        self.n_dmps = n_dmps
        self.n_basis = n_basis
        self.alpha_z = alpha_z
        self.beta_z = alpha_z / 4.0
        self.alpha_s = alpha_s

        # Basis centers: log-spaced on s ∈ (0, 1]
        self.c = np.exp(-alpha_s * np.linspace(0, 1, n_basis))
        # Widths proportional to inter-center spacing
        diffs = np.abs(np.diff(self.c, append=self.c[-1] * 0.5))
        self.h = 0.5 / (diffs + 1e-8) ** 2

        self.w: np.ndarray = np.zeros((n_dmps, n_basis))
        self._tau: float = 1.0
        self._y0: np.ndarray = np.zeros(n_dmps)
        self._goal: np.ndarray = np.zeros(n_dmps)

    # ── Public API ────────────────────────────────────────────────────────────

    def fit(self, y: np.ndarray, dt: float) -> None:
        """Learn weights from a demonstrated trajectory.

        Args:
            y:   (T, n_dmps) demonstrated joint angles.
            dt:  Time step between samples (seconds).
        """
        T, n = y.shape
        assert n == self.n_dmps, f"Expected {self.n_dmps} DOFs, got {n}"

        tau = (T - 1) * dt
        y0 = y[0].copy()
        goal = y[-1].copy()

        t_arr = np.arange(T) * dt
        s_arr = np.exp(-self.alpha_s * t_arr / tau)  # (T,)

        yd = np.gradient(y, dt, axis=0)    # (T, n_dmps)
        ydd = np.gradient(yd, dt, axis=0)  # (T, n_dmps)

        # Forcing function target: what f(s)·(g-y0) must equal
        f_target = (
            tau ** 2 * ydd
            - self.alpha_z * (self.beta_z * (goal - y) - tau * yd)
        )  # (T, n_dmps)

        # Basis activations: (T, n_basis)
        Psi = self._psi_batch(s_arr)

        # Locally-weighted linear regression, one weight per (DOF, basis)
        for d in range(self.n_dmps):
            amp = s_arr * (goal[d] - y0[d])  # (T,) — amplitude scaling
            for i in range(self.n_basis):
                psi_i = Psi[:, i]
                num = float(np.dot(psi_i * amp, f_target[:, d]))
                den = float(np.dot(psi_i, amp ** 2)) + 1e-10
                self.w[d, i] = num / den

        self._tau = tau
        self._y0 = y0
        self._goal = goal

    def rollout(
        self,
        y0: np.ndarray,
        goal: np.ndarray,
        tau: float | None = None,
        dt: float = 0.02,
    ) -> np.ndarray:
        """Generate a smooth trajectory from y0 to goal.

        Args:
            y0:   (n_dmps,) start joint configuration.
            goal: (n_dmps,) goal joint configuration.
            tau:  Duration in seconds. None ⟹ use fitted duration.
            dt:   Integration step (seconds).

        Returns:
            (T, n_dmps) joint trajectory.
        """
        if tau is None:
            tau = self._tau

        T = max(int(round(tau / dt)), 1) + 1
        y = y0.astype(float).copy()
        yd = np.zeros(self.n_dmps)
        traj = np.empty((T, self.n_dmps))
        traj[0] = y

        for step in range(1, T):
            t = step * dt
            s = float(np.exp(-self.alpha_s * t / tau))

            psi = self._psi_single(s)          # (n_basis,)
            psi_sum = psi.sum() + 1e-10

            # Forcing term: (n_dmps,) = (n_basis,)·(n_basis, n_dmps) / scalar · s · (g−y0)
            f = (psi @ self.w.T) / psi_sum * s * (goal - y0)  # (n_dmps,)

            ydd = (self.alpha_z * (self.beta_z * (goal - y) - tau * yd) + f) / tau ** 2
            yd = yd + ydd * dt
            y = y + yd * dt
            traj[step] = y

        return traj

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _psi_single(self, s: float) -> np.ndarray:
        return np.exp(-self.h * (s - self.c) ** 2)

    def _psi_batch(self, s_arr: np.ndarray) -> np.ndarray:
        diff = s_arr[:, None] - self.c[None, :]  # (T, n_basis)
        return np.exp(-self.h[None, :] * diff ** 2)
