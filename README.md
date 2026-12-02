# IEEE-Transactions-on-Cybernetics_RHELIOS

rhelios-hydro-resilience/
│
├── README.md                   # Documentation, installation, and citation guide
├── requirements.txt            # Python dependencies (numpy, scipy, matplotlib, etc.)
├── setup.py                    # Package installation configuration
├── main.py                     # Root-level comprehensive execution and orchestration script
│
├── data/                       # Directory for raw and preprocessed river basin records
│   ├── danube_grdc_1980_2025.csv
│   ├── rhine_icpr_data.csv
│   └── elbe_bfg_data.csv
│
├── rhelios/                    # Core Python package directory
│   ├── __init__.py             # Package initializer and version definitions
│   ├── normalization.py        # Rolling-window Z-score normalization module
│   ├── adversary.py            # Cyber-physical telemetry corruption & spoofing simulator
│   ├── optimization.py         # Online Mirror Descent (OMD) learner and Adaptive-Step-Regulator
│   ├── hydraulics.py           # Saint-Venant flow routing approximations and Euclidean projections
│   └── evaluation.py           # Regret computation, RMSE, MaxAE, and Wilcoxon statistical tests
│
└── experiments/                # Specialized execution scripts for paper figures and tables
    ├── run_baselines.py        # Baseline PINN and standard OGD model comparisons
    ├── run_ablation.py         # Ablation study variants (No alpha, Static learning rate)
    └── run_statistical_tests.py# Bootstrap confidence intervals and signed-rank validation


    # RHELIOS: Attack-Resilient Online Hydrological Optimization Framework
[![Python 3.8+](https://img.shields.io/badge/python-3.8%2B-blue.svg)](https://www.python.org/downloads/)

Official repository accompanying the research paper: **"Theoretical Synthesis: Cyber-Physical Resilience and Adversarial Dynamics in Hydrological Networks"**.

## Overview
RHELIOS integrates online convex optimization (OCO), rolling-window stationarization, and cyber-physical threat modeling to provide provable dynamic regret guarantees ($\mathcal{O}\left(\sqrt{T(1 + \mathcal{V}_T)}\right)$) for open-channel river network control under malicious sensor tampering and non-stationary environmental drift.

## Repository Structure
- `main.py`: Main execution script for simulation, ablation studies, and evaluation.
- `rhelios/`: Core modular package (`normalization.py`, `adversary.py`, `optimization.py`, `hydraulics.py`, `evaluation.py`).
- `experiments/`: Specialized evaluation scripts for statistical testing and baseline comparisons.

## Installation & Usage
1. Clone the repository:
   ```bash
   git clone [https://github.com/nacker5/IEEE-Transactions-on-Cybernetics_RHELIOS.git](https://github.com/nacker5/IEEE-Transactions-on-Cybernetics_RHELIOS.git)
   After downloading:
   cd folder-name (e.g., cd rhelios-hydro-resilience, ls, ...)
