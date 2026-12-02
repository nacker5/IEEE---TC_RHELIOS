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
