"""
RHELIOS: Statistical Validation and Performance Metrics
Computes RMSE, MaxAE, cumulative regret, and Wilcoxon signed-rank test statistics.
"""

import numpy as np
from scipy import stats
from typing import Dict, Tuple, Any
import logging

logger = logging.getLogger("RHELIOS-Evaluator")


class StatisticalEvaluator:
    """
    Provides robust statistical testing and error metric computation for scientific validation.
    """
    @staticmethod
    def compute_metrics(predictions: np.ndarray, ground_truth: np.ndarray) -> Dict[str, float]:
        """Computes Root Mean Square Error and Maximum Absolute Error."""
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
        """Performs non-parametric Wilcoxon signed-rank test comparing model vs baseline errors."""
        stat, p_value = stats.wilcoxon(model_errors, baseline_errors)
        logger.info(f"Wilcoxon test executed. Statistic: {stat:.4f}, p-value: {p_value:.5f}")
        return float(stat), float(p_value)

    @staticmethod
    def bootstrap_confidence_interval(data: np.ndarray, num_resamples: int = 5000, alpha: float = 0.05) -> Tuple[float, float]:
        """Calculates 95% bootstrap confidence intervals for empirical error distributions."""
        n = len(data)
        resampled_means = np.zeros(num_resamples)
        rng = np.random.default_rng(42)

        for i in range(num_resamples):
            sample = rng.choice(data, size=n, replace=True)
            resampled_means[i] = np.mean(sample)

        lower_percentile = 100.0 * (alpha / 2.0)
        upper_percentile = 100.0 * (1.0 - alpha / 2.0)
        ci_lower = np.percentile(resampled_means, lower_percentile)
        ci_upper = np.percentile(resampled_means, upper_percentile)
        return float(ci_lower), float(ci_upper)
