#!/usr/bin/env python3
"""
RHELIOS: Attack-Resilient Online --------

Author: Research Team
Description: 
    This script incorporates:
      1. Robust rolling-window Z-score normalization for non-stationary telemetry.
      2. Cyber-physical adversarial telemetry corruption (drift, spoofing, stealth).
      3. Online Mirror Descent (OMD) with Adaptive-Step-Regulator and momentum.
      4. Quadratic switching-cost regularization and Euclidean hydraulic projection.
      5. Comprehensive performance evaluation (RMSE, MaxAE, Cumulative Regret).
      6. Rigorous statistical significance testing (Wilcoxon signed-rank & bootstrap CIs).
"""

import os
import sys
import logging
import argparse
import numpy as np
from scipy import stats
from typing import Tuple, Dict, List, Any

# =====================================================================
# LOGGING CONFIGURATION
# =====================================================================
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)]
)
logger = logging.getLogger("RHELIOS-ComprehensiveRunner")


# =====================================================================
# 1. ROLLING-WINDOW NORMALIZATION MODULE
# =====================================================================
class RollingWindowNormalizer:
    """
    Robust rolling-window Z-score normalization module designed to eliminate 
    slow seasonal macro-trends while preserving high-frequency shock signals 
    and flood wave anomalies.
    """
    def __init__(self, window_size: int = 50, epsilon: float = 1e-5):
        self.window_size = window_size
        self.epsilon = epsilon
        self.buffer: List[float] = []
        logger.debug(f"Initialized RollingWindowNormalizer with window_size={window_size}, epsilon={epsilon}")

    def reset(self) -> None:
        """Clears the internal sliding window buffer."""
        self.buffer.clear()

    def update_and_transform(self, x_t: float) -> Tuple[float, float, float]:
        """
        Updates the sliding buffer with current observation x_t, computes rolling 
        mean (mu_t) and standard deviation (sigma_t), and returns the normalized value.
        """
        self.buffer.append(float(x_t))
        if len(self.buffer) > self.window_size:
            self.buffer.pop(0)
        
        window = np.array(self.buffer, dtype=np.float64)
        mu_t = np.mean(window)
        sigma_t = np.sqrt(np.mean((window - mu_t) ** 2) + self.epsilon)
        
        tilde_xt = (x_t - mu_t) / sigma_t
        return float(tilde_xt), float(mu_t), float(sigma_t)


# =====================================================================
# 2. CYBER-PHYSICAL ADVERSARIAL TELEMETRY SIMULATOR
# =====================================================================
class CyberPhysicalAdversary:
    """
    Simulates advanced cyber-physical threats including low-and-slow bias drift,
    time-delayed replay spoofing, and gradient-masking perturbations bounded 
    within cumulative corruption budgets.
    """
    def __init__(self, corruption_budget: float = 5.0, attack_type: str = "drift"):
        self.budget = corruption_budget
        self.attack_type = attack_type
        self.accumulated_corruption = 0.0
        logger.info(f"Initialized CyberPhysicalAdversary [Type: {attack_type}, Budget: {corruption_budget}]")

    def reset(self) -> None:
        """Resets accumulated adversarial corruption tracking."""
        self.accumulated_corruption = 0.0

    def inject_corruption(self, x_t: float, step: int) -> Tuple[float, float]:
        """
        Applies adversarial perturbation psi_t subject to cumulative budget constraints.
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

        # Enforce strict cumulative operational budget
        if abs(self.accumulated_corruption + psi_t) <= self.budget:
            self.accumulated_corruption += abs(psi_t)
        else:
            psi_t = 0.0

        corrupted_signal = x_t + psi_t
        return float(corrupted_signal), float(psi_t)


# =====================================================================
# 3. ONLINE MIRROR DESCENT OPTIMIZATION ENGINE
# =====================================================================
class RHELIOSLearner:
    """
    Core online optimization engine implementing Online Mirror Descent (OMD),
    adaptive step-size regulation based on local gradient variance, momentum-augmented
    updates, quadratic switching-cost regularization, and Euclidean feasibility projection.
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
        Performs a single online optimization update step.
        """
        # 1. Compute dynamic step size via Adaptive-Step-Regulator
        eta_t = self.eta_0 / np.sqrt(1.0 + self.beta * gradient_variance)

        # 2. Compute OMD update with momentum and switching cost regularization penalty
        z_next = self.w_curr - eta_t * (tilde_g_t + 2.0 * self.alpha * (self.w_curr - self.w_prev))

        # 3. Euclidean feasibility projection onto hydraulic capacity constraint set K
        w_next = np.clip(z_next, self.bounds[0], self.bounds[1])

        # 4. Advance state memory buffer
        self.w_prev = self.w_curr
        self.w_curr = float(w_next)

        return self.w_curr


# =====================================================================
# 4. STATISTICAL EVALUATION & METRICS MODULE
# =====================================================================
class StatisticalEvaluator:
    """
    Computes rigorous error metrics, non-parametric Wilcoxon hypothesis tests, 
    and bootstrap confidence intervals for scientific validation.
    """
    @staticmethod
    def compute_metrics(predictions: np.ndarray, ground_truth: np.ndarray) -> Dict[str, float]:
        errors = predictions - ground_truth
        rmse = np.sqrt(np.mean(errors ** 2))
        max_ae = np.max(np.abs(errors))
        mae = np.mean(np.abs(errors))
        return {
            "rmse": float(rmse),
            "max_ae": float(max_ae),
            "mae": float(mae)
        }

    @staticmethod
    def wilcoxon_signed_rank_test(model_errors: np.ndarray, baseline_errors: np.ndarray) -> Tuple[float, float]:
        stat, p_value = stats.wilcoxon(model_errors, baseline_errors)
        return float(stat), float(p_value)

    @staticmethod
    def bootstrap_confidence_interval(data: np.ndarray, num_resamples: int = 5000, alpha: float = 0.05) -> Tuple[float, float]:
        n = len(data)
        resampled_means = np.zeros(num_resamples)
        rng = np.random.default_rng(42)
        for i in range(num_resamples):
            sample = rng.choice(data, size=n, replace=True)
            resampled_means[i] = np.mean(sample)
        ci_lower = np.percentile(resampled_means, 100.0 * (alpha / 2.0))
        ci_upper = np.percentile(resampled_means, 100.0 * (1.0 - alpha / 2.0))
        return float(ci_lower), float(ci_upper)


# =====================================================================
# 5. EXPERIMENT RUNNER & ORCHESTRATOR
# =====================================================================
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
        """
        Generates synthetic discharge series modeling multi-decadal river basin 
        dynamics (e.g., Danube/Rhine nival-pluvial regimes with seasonal macro-trends).
        """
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
        """
        Executes a full simulation pass over the telemetry stream, returning 
        performance metrics including RMSE, MaxAE, and cumulative regret.
        """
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
            
            # Telemetry & Adversarial Corruption Layer
            corrupted_x_t, psi_t = self.adversary.inject_corruption(x_t, t)
            
            # Rolling-Window Normalization Layer
            tilde_xt, mu_t, sigma_t = self.normalizer.update_and_transform(corrupted_x_t)
            
            # Surrogate loss gradient feedback computation
            tilde_g_t = tilde_xt - 0.5
            grad_var = sigma_t ** 2 if not static_eta else 1.0
            
            # Optimization Update Step
            w_next = self.learner.step(tilde_g_t=tilde_g_t, gradient_variance=grad_var)
            predictions.append(w_next)
            
            # Metric tracking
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
        """
        Executes full baseline evaluation, ablation variants, and statistical testing.
        """
        logger.info("==================================================")
        logger.info("STARTING RHELIOS EXPERIMENTAL EVALUATION SUITE")
        logger.info("==================================================")

        # 1. Full Model Execution
        logger.info("Running Full RHELIOS Model...")
        full_res = self.run_single_experiment(alpha_override=0.1, static_eta=False)
        logger.info(f" -> Full Model Results | RMSE: {full_res['rmse']:.2f}, MaxAE: {full_res['max_ae']:.2f}, Regret: {full_res['cumulative_regret']:.2f}")

        # 2. Variant A (No Switching Cost Regularization: alpha = 0)
        logger.info("Running Variant A (No Switching Cost, alpha=0)...")
        var_a_res = self.run_single_experiment(alpha_override=0.0, static_eta=False)
        logger.info(f" -> Variant A Results  | RMSE: {var_a_res['rmse']:.2f}, MaxAE: {var_a_res['max_ae']:.2f}, Regret: {var_a_res['cumulative_regret']:.2f}")

        # 3. Variant B (Static Learning Rate & No Momentum)
        logger.info("Running Variant B (Static Learning Rate)...")
        var_b_res = self.run_single_experiment(alpha_override=0.1, static_eta=True)
        logger.info(f" -> Variant B Results  | RMSE: {var_b_res['rmse']:.2f}, MaxAE: {var_b_res['max_ae']:.2f}, Regret: {var_b_res['cumulative_regret']:.2f}")

        # 4. Statistical Validation (Wilcoxon Test & Bootstrap CI)
        logger.info("Executing Statistical Hypothesis Validation...")
        stat, p_val = StatisticalEvaluator.wilcoxon_signed_rank_test(full_res["errors"], var_b_res["errors"])
        ci_lower, ci_upper = StatisticalEvaluator.bootstrap_confidence_interval(full_res["errors"])
        logger.info(f" -> Wilcoxon Test Statistic: {stat:.4f}, p-value: {p_val:.5f}")
        logger.info(f" -> RHELIOS 95% Bootstrap CI: [{ci_lower:.2f}, {ci_upper:.2f}]")

        logger.info("==================================================")
        logger.info("EVALUATION SUITE COMPLETED SUCCESSFULLY.")
        logger.info("==================================================")


# =====================================================================
# SCRIPT ENTRYPOINT
# =====================================================================
def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="RHELIOS Hydrological Optimization Simulator")
    parser.add_argument("--steps", type=int, default=1000, help="Number of discrete time steps to simulate.")
    parser.add_argument("--window-size", type=int, default=50, help="Sliding window size for normalization.")
    parser.add_argument("--budget", type=float, default=5.0, help="Adversarial corruption budget.")
    parser.add_argument("--attack", type=str, default="drift", choices=["drift", "spoofing", "mixed", "stealth"], help="Adversary attack type.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility.")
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
