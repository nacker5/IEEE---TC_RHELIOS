#!/usr/bin/env python3
"""
RHELIOS: Attack-Resilient Online Hydrological Optimization Framework
Main Orchestration and Evaluation Script

Author: Research Team
Description: 
    Implements the end-to-end experimental testbed for RHELIOS, incorporating 
    normalization, adversarial telemetry corruption, online mirror descent, 
    ablation variants, and statistical validation.
"""

import os
import sys
import logging
import argparse
import numpy as np
from typing import Dict, Any

from rhelios.normalization import RollingWindowNormalizer
from rhelios.adversary import CyberPhysicalAdversary
from rhelios.optimization import RHELIOSLearner
from rhelios.evaluation import StatisticalEvaluator

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("RHELIOS-Core")


class HydrologicalExperimentRunner:
    """
    Orchestrates experiment execution across datasets, ablation configurations,
    evaluation metrics computation, and statistical hypothesis testing.
    """
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.steps = config.get("steps", 1000)
        self.normalizer = RollingWindowNormalizer(
            window_size=config.get("window_size", 50),
            epsilon=config.get("epsilon", 1e-5)
        )
        self.adversary = CyberPhysicalAdversary(
            corruption_budget=config.get("corruption_budget", 5.0),
            attack_type=config.get("attack_type", "drift")
        )
        self.learner = RHELIOSLearner(
            eta_0=config.get("eta_0", 0.01),
            alpha=config.get("alpha", 0.1),
            beta=config.get("beta", 1.0),
            constraint_bounds=config.get("bounds", (0.0, 5000.0))
        )

    def generate_synthetic_stream(self) -> np.ndarray:
        np.random.seed(self.config.get("seed", 42))
        t = np.arange(self.steps, dtype=np.float64)
        base_flow = 2000.0 + 600.0 * np.sin(2.0 * np.pi * t / 365.0)
        stochastic_noise = 120.0 * np.random.randn(self.steps)
        surges = np.zeros(self.steps, dtype=np.float64)
        for surge_idx in [200, 450, 750]:
            if surge_idx < self.steps:
                surges[surge_idx:surge_idx+15] += 1100.0 * np.sin(np.linspace(0, np.pi, 15))
        
        stream = base_flow + stochastic_noise + surges
        return np.clip(stream, 100.0, 5000.0)

    def run_single_experiment(self, alpha_override: float = None, static_eta: bool = False) -> Dict[str, Any]:
        self.normalizer.reset()
        self.adversary.reset()
        self.learner.reset()

        if alpha_override is not None:
            self.learner.alpha = alpha_override

        stream = self.generate_synthetic_stream()
        predictions = []
        regrets = []
        errors = []

        for t in range(self.steps):
            x_t = stream[t]
            corrupted_x_t, psi_t = self.adversary.inject_corruption(x_t, t)
            tilde_xt, mu_t, sigma_t = self.normalizer.update_and_transform(corrupted_x_t)
            
            tilde_g_t = tilde_xt - 0.5
            grad_var = sigma_t ** 2 if not static_eta else 1.0
            
            w_next = self.learner.step(tilde_g_t=tilde_g_t, gradient_variance=grad_var)
            predictions.append(w_next)
            
            inst_error = abs(w_next - x_t)
            errors.append(inst_error)
            regrets.append(inst_error ** 2)

        predictions_arr = np.array(predictions)
        errors_arr = np.array(errors)
        
        metrics = StatisticalEvaluator.compute_metrics(predictions_arr, stream)
        cumulative_regret = float(np.sum(regrets))

        return {
            "rmse": metrics["rmse"],
            "max_ae": metrics["max_ae"],
            "cumulative_regret": cumulative_regret,
            "errors": errors_arr
        }

    def execute_evaluation_suite(self) -> None:
        logger.info("==================================================")
        logger.info("STARTING RHELIOS EXPERIMENTAL EVALUATION SUITE")
        logger.info("==================================================")

        # 1. Full Model Execution
        logger.info("Running Full RHELIOS Model...")
        full_res = self.run_single_experiment(alpha_override=0.1, static_eta=False)
        logger.info(f" -> Full Model | RMSE: {full_res['rmse']:.2f}, MaxAE: {full_res['max_ae']:.2f}, Regret: {full_res['cumulative_regret']:.2f}")

        # 2. Variant A (No Switching Cost: alpha = 0)
        logger.info("Running Variant A (No Switching Cost, alpha=0)...")
        var_a_res = self.run_single_experiment(alpha_override=0.0, static_eta=False)
        logger.info(f" -> Variant A  | RMSE: {var_a_res['rmse']:.2f}, MaxAE: {var_a_res['max_ae']:.2f}, Regret: {var_a_res['cumulative_regret']:.2f}")

        # 3. Variant B (Static Learning Rate & No Momentum)
        logger.info("Running Variant B (Static Learning Rate)...")
        var_b_res = self.run_single_experiment(alpha_override=0.1, static_eta=True)
        logger.info(f" -> Variant B  | RMSE: {var_b_res['rmse']:.2f}, MaxAE: {var_b_res['max_ae']:.2f}, Regret: {var_b_res['cumulative_regret']:.2f}")

        # 4. Statistical Validation (Wilcoxon Test)
        logger.info("Executing Wilcoxon Signed-Rank Hypothesis Validation...")
        stat, p_val = StatisticalEvaluator.wilcoxon_signed_rank_test(full_res["errors"], var_b_res["errors"])
        logger.info(f" -> Wilcoxon Test Statistic: {stat:.4f}, p-value: {p_val:.5f}")

        logger.info("==================================================")
        logger.info("EVALUATION SUITE COMPLETED SUCCESSFULLY.")
        logger.info("==================================================")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RHELIOS Hydrological Optimization Simulator")
    parser.add_argument("--steps", type=int, default=1000, help="Number of discrete time steps.")
    parser.add_argument("--window-size", type=int, default=50, help="Sliding window size.")
    parser.add_argument("--budget", type=float, default=5.0, help="Adversarial corruption budget.")
    parser.add_argument("--attack", type=str, default="drift", choices=["drift", "spoofing", "mixed"], help="Attack type.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_arguments()
    config = {
        "steps": args.steps,
        "window_size": args.window_size,
        "corruption_budget": args.budget,
        "attack_type": args.attack,
        "seed": args.seed,
        "eta_0": 0.01,
        "alpha": 0.1,
        "beta": 1.0,
        "epsilon": 1e-5,
        "bounds": (0.0, 5000.0)
    }

    runner = HydrologicalExperimentRunner(config)
    runner.execute_evaluation_suite()
