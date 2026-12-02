"""
RHELIOS: Cyber-Physical Adversarial Telemetry Simulator
"""

import numpy as np
from typing import Tuple

class CyberPhysicalAdversary:
    """
    Simulates malicious perturbations (psi_t) constrained within cumulative budgets.
    """
    def __init__(self, corruption_budget: float = 5.0, attack_type: str = "drift"):
        self.budget = corruption_budget
        self.attack_type = attack_type
        self.accumulated_corruption = 0.0

    def reset(self) -> None:
        self.accumulated_corruption = 0.0

    def inject_corruption(self, x_t: float, step: int) -> Tuple[float, float]:
        if self.accumulated_corruption >= self.budget:
            return x_t, 0.0

        psi_t = 0.0
        if self.attack_type == "drift":
            psi_t = 0.02 * np.sin(step / 10.0)
        elif self.attack_type == "spoofing" and step % 50 == 0:
            psi_t = 1.5
        elif self.attack_type == "mixed":
            psi_t = 0.015 * np.cos(step / 8.0) + (1.2 if step % 60 == 0 else 0.0)

        if abs(self.accumulated_corruption + psi_t) <= self.budget:
            self.accumulated_corruption += abs(psi_t)
        else:
            psi_t = 0.0

        corrupted_signal = x_t + psi_t
        return float(corrupted_signal), float(psi_t)
