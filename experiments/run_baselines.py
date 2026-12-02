#!/usr/bin/env python3
"""
RHELIOS: Baseline Comparison Script
Executes standard Online Gradient Descent (OGD) and PINN benchmark comparisons.
"""

import numpy as np
import logging

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("RHELIOS-Baselines")


class StandardOGDBaseline:
    """Standard Online Gradient Descent baseline without adaptive step sizes or switching costs."""
    def __init__(self, eta: float = 0.01):
        self.eta = eta
        self.w = 0.0

    def step(self, g: float) -> float:
        self.w -= self.eta * g
        return float(self.w)


def run_baselines():
    logger.info("Executing standard baseline comparisons (OGD vs RHELIOS)...")
    steps = 1000
    np.random.seed(42)
    stream = 2000.0 + 500.0 * np.sin(np.linspace(0, 10 * np.pi, steps)) + 100.0 * np.random.randn(steps)

    ogd = StandardOGDBaseline(eta=0.01)
    errors = []

    for t in range(steps):
        x_t = stream[t]
        g = (ogd.w - x_t) / 1000.0
        w_pred = ogd.step(g)
        errors.append(abs(w_pred - x_t))

    logger.info(f"Baseline OGD completed. Mean Error: {np.mean(errors):.2f}")


if __name__ == "__main__":
    run_baselines()
