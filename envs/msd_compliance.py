"""Virtual mass-spring-damper for force-adaptive compliance.

Adapted from the task-space MSD idea in compliant-quadruped-locomotion:
external contact force drives a critically damped virtual spring; the
resulting deformation softens joint impedance so the robot yields under
load instead of fighting impacts with a rigid PD.
"""

from __future__ import annotations

import numpy as np


class MassSpringDamper3D:
    """Discrete 3-DOF MSD: M x'' + D x' + K x = F_ext."""

    def __init__(
        self,
        mass: float = 5.0,
        stiffness: float = 800.0,
        dt: float = 0.005,
        force_clip: float = 400.0,
        deform_clip: float = 0.15,
    ):
        self.M = float(max(mass, 1e-3))
        self.dt = float(dt)
        self.force_clip = float(force_clip)
        self.deform_clip = float(deform_clip)
        self.x = np.zeros(3, dtype=np.float32)
        self.v = np.zeros(3, dtype=np.float32)
        self.set_stiffness(stiffness)

    def set_stiffness(self, stiffness: float) -> None:
        self.K = float(max(stiffness, 1.0))
        # Critical damping: D = 2 sqrt(M K)
        self.D = float(2.0 * np.sqrt(self.M * self.K))

    def reset(self) -> None:
        self.x[:] = 0.0
        self.v[:] = 0.0

    def step(self, force: np.ndarray) -> np.ndarray:
        f = np.asarray(force, dtype=np.float32).reshape(3)
        f = np.clip(f, -self.force_clip, self.force_clip)
        # Semi-implicit Euler on M a + D v + K x = F
        a = (f - self.D * self.v - self.K * self.x) / self.M
        self.v = self.v + a * self.dt
        self.x = self.x + self.v * self.dt
        self.x = np.clip(self.x, -self.deform_clip, self.deform_clip)
        return self.x.copy()

    @property
    def deformation_norm(self) -> float:
        return float(np.linalg.norm(self.x))
