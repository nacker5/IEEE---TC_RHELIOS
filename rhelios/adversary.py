"""
RHELIOS: Cyber-Physical Adversarial Telemetry Simulator
Models low-and-slow bias injection, replay spoofing, and gradient masking attacks.
"""

import numpy as np
from typing import Tuple
import logging

logger = logging.getLogger("RHELIOS-Adversary")


class CyberPhysicalAdversary:
    """
    Simulates adversarial telemetry manipulation subject to cumulative operational budgets.
    """
    def __init__(self, corruption_budget: float = 5.0, attack_type: str = "drift"):
        self.budget = corruption_budget
        self.attack_type = attack_type
        self.accumulated_corruption = 0.0
        logger.info(f"Initialized CyberPhysicalAdversary [Type: {attack_type}, Budget: {corruption_budget}]")

    def reset(self) -> None:
        """Resets accumulated adversarial corruption budget tracking."""
        self.accumulated_corruption = 0.0

    def inject_corruption(self, x_t: float, step: int) -> Tuple[float, float]:
        """
        Injects bounded adversarial perturbation psi_t into telemetry stream x_t.
        """
        if self.accumulated_corruption >= self.budget:
            return float(x_t), 0.0

        psi_t = 0.0
        if self.attack_type == "drift":
            psi_t = 0.02 * np.sin(step / 10.0)
        elif self.attack_type == "spoofing" and step % 50 == 0:
            psi_t = 1.5
        elif self.attack_type == "mixed":
            psi_t = 0.015 * np.cos(step / 8.0) + (1.2 if step % 60 == 0 else 0.0)
        elif self.attack_type == "stealth":
            psi_t = 0.005 * np.exp(-((step % 200 - 100) ** 2) / 1000.0)

        # Enforce strict cumulative operational corruption budget
        if abs(self.accumulated_corruption + psi_t) <= self.budget:
            self.accumulated_corruption += abs(psi_t)
        else:
            psi_t = 0.0

        corrupted_signal = x_t + psi_t
        return float(corrupted_signal), float(psi_t)
