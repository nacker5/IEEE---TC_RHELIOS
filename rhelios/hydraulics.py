"""
RHELIOS: Hydraulic Routing and Feasibility Projection Module
Simulates simplified Saint-Venant channel routing and Euclidean projection operators.
"""

import numpy as np
from typing import Tuple
import logging

logger = logging.getLogger("RHELIOS-Hydraulics")


class EuclideanFeasibilityProjector:
    """
    Enforces hydraulic capacity constraints via Euclidean projection onto convex set K.
    """
    def __init__(self, lower_bound: float = 0.0, upper_bound: float = 5000.0):
        self.lb = lower_bound
        self.ub = upper_bound

    def project(self, z: np.ndarray) -> np.ndarray:
        """Projects control action vectors onto bounded operational manifold K."""
        return np.clip(z, self.lb, self.ub)


class HydraulicRoutingSimulator:
    """
    Approximates open-channel flow propagation and spatial-temporal lags 
    governed by Saint-Venant mass and momentum equations.
    """
    def __init__(self, reach_length_km: float = 25.0, wave_speed_ms: float = 1.5):
        self.length = reach_length_km
        self.c = wave_speed_ms
        self.lag_steps = int((reach_length_km * 1000.0) / (wave_speed_ms * 3600.0))
        logger.debug(f"Initialized HydraulicRoutingSimulator [Reach: {reach_length_km}km, Lag: {self.lag_steps} steps]")

    def propagate_flow(self, upstream_history: list, current_inflow: float) -> float:
        """Simulates spatial-temporal flow propagation lag across river network reaches."""
        upstream_history.append(current_inflow)
        if len(upstream_history) > max(1, self.lag_steps):
            upstream_history.pop(0)
        return float(upstream_history[0])
