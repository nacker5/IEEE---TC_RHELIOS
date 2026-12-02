"""
RHELIOS: Rolling-Window Normalization Module
Implements dynamic sliding-window Z-score normalization to isolate high-frequency 
shock signals from seasonal macro-trends.
"""

import numpy as np
from typing import Tuple, List
import logging

logger = logging.getLogger("RHELIOS-Normalizer")


class RollingWindowNormalizer:
    """
    Computes rolling means and standard deviations over historical sliding windows.
    """
    def __init__(self, window_size: int = 50, epsilon: float = 1e-5):
        self.window_size = window_size
        self.epsilon = epsilon
        self.buffer: List[float] = []
        logger.debug(f"Initialized RollingWindowNormalizer [Window: {window_size}, Epsilon: {epsilon}]")

    def reset(self) -> None:
        """Clears the internal sliding window buffer."""
        self.buffer.clear()

    def update_and_transform(self, x_t: float) -> Tuple[float, float, float]:
        """
        Updates the buffer with current observation x_t and computes normalized value.
        
        Args:
            x_t (float): Current raw telemetry observation.
            
        Returns:
            Tuple[float, float, float]: Normalized signal tilde_x_t, rolling mean mu_t, rolling std sigma_t.
        """
        self.buffer.append(float(x_t))
        if len(self.buffer) > self.window_size:
            self.buffer.pop(0)
        
        window = np.array(self.buffer, dtype=np.float64)
        mu_t = np.mean(window)
        sigma_t = np.sqrt(np.mean((window - mu_t) ** 2) + self.epsilon)
        
        tilde_xt = (x_t - mu_t) / sigma_t
        return float(tilde_xt), float(mu_t), float(sigma_t)

    def batch_transform(self, series: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Applies rolling window transformation across an entire historical array.
        """
        n = len(series)
        normalized = np.zeros(n, dtype=np.float64)
        means = np.zeros(n, dtype=np.float64)
        stds = np.zeros(n, dtype=np.float64)

        for i in range(n):
            tilde_x, mu, sigma = self.update_and_transform(series[i])
            normalized[i] = tilde_x
            means[i] = mu
            stds[i] = sigma

        return normalized, means, stds
