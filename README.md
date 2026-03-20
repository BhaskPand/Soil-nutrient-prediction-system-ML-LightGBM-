# Soil Nutrient Prediction ML Pipeline

## Overview
This repository contains a production-ready machine learning pipeline for predicting 12 essential soil nutrient concentrations using 21-wavelength Near-Infrared (NIR) spectral reflectance readings (200–940 nm). The system automatically trains, evaluates, and selects the best statistical models for each nutrient and maps the predictions into actionable agronomic advice.

## Problem Statement
Traditional soil nutrient analysis is slow, expensive, and requires destructive chemical testing. This project provides a non-destructive alternative using NIR spectroscopy. By training machine learning models on spectral signatures, we can rapidly predict soil health indicators (N, P₂O₅, K, OC, Ca, Mg, S, Fe, Mn, Zn, Cu, B) to evaluate true fertility potential and provide localized fertiliser action plans (LOW / MEDIUM / HIGH).

## Folder Structure
```text
project_root/
├── src/
│   ├── data/         # Data loading and feature mapping
│   ├── features/     # Spectral signal preprocessing pipelines
│   ├── models/       # Algorithm definitions and main training orchestrator
│   └── utils/        # Visualisation and GPU acceleration scripts
├── data/
│   └── raw/          # Input dataset directory
├── models/
│   └── saved_models/ # Stored .joblib trained pipelines
├── reports/
│   └── figures/      # Training performance graphs
├── notebooks/        # Jupyter scratchpads for EDA
├── configs/          # Hyperparameter and agronomic threshold configurations
├── requirements.txt  # Python environment dependencies
├── main.py           # Production inference entry point
└── README.md         # Documentation
```

## Setup Instructions
The pipeline is designed to be lightweight and deployable across CPU and GPU hardware.

**1. Create a Virtual Environment**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**2. Install Dependencies**
```bash
pip install -r requirements.txt
```

*(Note: For GPU acceleration, ensure your CUDA drivers correspond with your specific `xgboost` or RAPIDS `cuml` packages. GPU acceleration will automatically gracefully fallback to CPU if unavailable).*

## Model Details
The system utilizes an ensemble competitive approach per nutrient target:
1. **LightGBM** - Efficient gradient boosting framework
2. **XGBoost** - Robust gradient boosted decision trees
3. **Random Forest** - Resilient parallel ensemble learning
4. **Partial Least Squares Regression (PLSR)** - The industry gold-standard linear baseline for overcoming complex spectroscopic noise.
5. **Regularized Baselines (Ridge, ElasticNet)** - To rigorously anchor trace-nutrient variance and prevent over-fitting mathematically.

**Preprocessing Pipeline:**
Standard Normal Variate (SNV) → Savitzky-Golay 1st Derivative (Smoothing) → Standard Scaler.

## How to Run Inference

1. Store your target soil file (containing spectral bands) in `data/raw/`
2. Open `main.py` and assign `INPUT_FILE` to your target file path.
3. Run the inference engine:
```bash
python3 main.py
```
The resulting predictions and agronomic advice will be saved automatically to `reports/predictions.csv`.

*(To retrain the models from scratch on new data, point `TRAINING_FILE` in `src/models/train.py` to your labeled dataset and run `python3 src/models/train.py` from the project root.)*
