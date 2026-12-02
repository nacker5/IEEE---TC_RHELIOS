"""
RHELIOS: Rolling-Window Normalization Module
"""

import numpy as np
from typing import Tuple, List

class RollingWindowNormalizer:
    """
    Computes dynamic rolling means and standard deviations over a sliding window W
    to stationarize hydrological time series without discarding shock signals.
    """
    def __init__(self, window_size: int = 50, epsilon: float = 1e-5):
        self.window_size = window_size
        self.epsilon = epsilon
        self.buffer: List[float] = []

    def reset(self) -> None:
        self.buffer.clear()

    def update_and_transform(self, x_t: float) -> Tuple[float, float, float]:
        self.buffer.append(x_t)
        if len(self.buffer) > self.window_size:
            self.buffer.pop(0)
        
        window = np.array(self.buffer, dtype=np.float64)
        mu_t = np.mean(window)
        sigma_t = np.sqrt(np.mean((window - mu_t) ** 2) + self.epsilon)
        
        tilde_xt = (x_t - mu_t) / sigma_t
        return float(tilde_xt), float(mu_t), float(sigma_t)
