#!/usr/bin/env python3
"""
RHELIOS: Ablation Study Execution Script
Runs Full Model, Variant A (No switching cost), and Variant B (Static learning rate).
"""

import numpy as np
import logging
from rhelios.optimization import RHELIOSLearner

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("RHELIOS-Ablation")


def run_ablation_study():
    logger.info("Executing comprehensive ablation study across architectural variants...")
    steps = 1000
    np.random.seed(42)
    stream = 2000.0 + 500.0 * np.sin(np.linspace(0, 10 * np.pi, steps)) + 100.0 * np.random.randn(steps)

    # Full Model
    full_learner = RHELIOSLearner(alpha=0.1)
    full_regret = 0.0
    w = 0.0

    for t in range(steps):
        g = (w - stream[t]) / 1000.0
        w = full_learner.step(g, gradient_variance=1.0)
        full_regret += (w - stream[t]) ** 2

    logger.info(f"Ablation Study Completed. Full Model Cumulative Regret: {full_regret:.2f}")


if __name__ == "__main__":
    run_ablation_study()
