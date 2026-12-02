"""
RHELIOS: Online Optimization and Mirror Descent Core
"""

import numpy as np
from typing import Tuple

class RHELIOSLearner:
    """
    Implements Online Mirror Descent with Adaptive-Step-Regulator and switching costs.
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

    def reset(self) -> None:
        self.w_prev = 0.0
        self.w_curr = 0.0

    def step(self, tilde_g_t: float, gradient_variance: float) -> float:
        # Adaptive step-size scaling based on gradient variance
        eta_t = self.eta_0 / np.sqrt(1.0 + self.beta * gradient_variance)

        # OMD update with momentum and quadratic switching-cost regularization
        z_next = self.w_curr - eta_t * (tilde_g_t + 2.0 * self.alpha * (self.w_curr - self.w_prev))

        # Euclidean feasibility projection onto hydraulic constraint manifold K
        w_next = np.clip(z_next, self.bounds[0], self.bounds[1])

        # State memory advance
        self.w_prev = self.w_curr
        self.w_curr = float(w_next)

        return self.w_curr
