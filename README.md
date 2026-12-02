# IEEE-Transactions-on-Cybernetics_RHELIOS
rhelios-hydro-resilience/
│
├── README.md                   # Comprehensive repository documentation
├── requirements.txt            # Python dependencies
├── setup.py                    # Package configuration for installation
├── main.py                     # Production-grade root orchestrator & experiment runner
│
├── data/                       # Directory for station datasets
│   ├── danube_grdc_1980_2025.csv
│   └── rhine_icpr_data.csv
│
└── rhelios/                    # Core modular Python package
    ├── __init__.py             # Package initializer
    ├── normalization.py        # Rolling-window Z-score normalizer
    ├── adversary.py            # Cyber-physical telemetry adversary
    ├── optimization.py         # RHELIOS OMD learner and regulator
    └── evaluation.py           # Statistical metrics and validation tests
