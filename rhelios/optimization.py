"""
RHELIOS: Online Optimization and Mirror Descent Core
Implements Online Mirror Descent (OMD), Adaptive-Step-Regulator, momentum, 
and quadratic switching-cost regularization.
"""

import numpy as np
from typing import Tuple
import logging

logger = logging.getLogger("RHELIOS-Optimizer")


class RHELIOSLearner:
    """
    Core algorithmic optimization engine for robust hydrological control.
    """
    def __init__(
        self, 
        eta_0: float = 0.01, 
        alpha: float = 0.1, 
        beta: float = 1.0, 
        constraint_bounds: Tuple[float, float] = (0.0, 5000.0)
    ):
        self.eta_0 = eta_0
        self.alpha = alpha
        self.beta = beta
        self.bounds = constraint_bounds
        self.w_prev = 0.0
        self.w_curr = 0.0
        logger.info(f"Initialized RHELIOSLearner [eta_0={eta_0}, alpha={alpha}, beta={beta}, bounds={constraint_bounds}]")

    def reset(self) -> None:
        """Resets internal learner state memory."""
        self.w_prev = 0.0
        self.w_curr = 0.0

    def step(self, tilde_g_t: float, gradient_variance: float) -> float:
        """
        Performs a single online mirror descent update step with adaptive step-size scaling.
        """
        # 1. Compute dynamic learning rate via Adaptive-Step-Regulator
        eta_t = self.eta_0 / np.sqrt(1.0 + self.beta * gradient_variance)

        # 2. Compute OMD update with momentum and switching cost regularization penalty
        z_next = self.w_curr - eta_t * (tilde_g_t + 2.0 * self.alpha * (self.w_curr - self.w_prev))

        # 3. Euclidean feasibility projection onto hydraulic capacity constraint set K
        w_next = np.clip(z_next, self.bounds[0], self.bounds[1])

        # 4. Advance state memory buffer
        self.w_prev = self.w_curr
        self.w_curr = float(w_next)

        return self.w_curr
