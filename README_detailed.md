# DeFi Fraud Detection

A comprehensive machine learning and deep learning framework for detecting fraudulent activities in Decentralized Finance (DeFi) protocols. This project implements an end-to-end pipeline from raw blockchain data extraction to production-ready fraud detection models.

## Overview

This framework analyzes transaction patterns across multiple DeFi protocols—including DEXes (Uniswap, SushiSwap, Curve), lending platforms (Aave, Compound), and NFT marketplaces—to identify addresses exhibiting fraudulent behavior.

## Pipeline Architecture

### 1. Data Ingestion & Storage
- **DuckDB** serves as the lightweight analytical database for storing raw transaction data from various DeFi protocols
- Each protocol has dedicated tables (`proto_<protocol_name>`) with automatic discovery
- Data is accessed via `data/db_connector.py` with robust query execution

### 2. Feature Engineering
Multi-layered feature extraction across transaction, protocol, and behavioral dimensions:

| Category | Features |
|----------|----------|
| **General** | Transaction count, value statistics, gas metrics, failed tx ratio |
| **Temporal** | Active days, tx frequency, inter-transaction timing, burstiness score, session count |
| **Lending** | Flashloan detection, borrow/repay ratios, health factor analysis |
| **DEX** | Liquidity add/remove ratios, swap patterns |
| **Cross-Protocol** | Protocol diversity, multi-domain user detection, dominant protocol analysis |
| **Token** | Stablecoin ratios, token transfer patterns |
| **NFT** | Collection interactions, floor price deviations |

Run feature extraction:
```bash
python batch_addr_feature_extractor.py
python merge_postprocessor.py
```

### 3. Data Fusion
Combines Ethereum fraud labels with enriched DeFi features:
```bash
python ml/fuse_eth_defi_features.py
```
Outputs: `data/final/fused_eth_defi_dataset.parquet`

### 4. Exploratory Data Analysis
Comprehensive EDA scripts with statistical summaries and visualizations:
- Feature distributions (address-level, protocol-level)
- Correlation analysis
- Class imbalance assessment

Visualization outputs in `EDA/plots/`

## Models & Experiments

The `model/` directory contains rigorous ML experiments with MLflow tracking:

| Model | File | Description |
|-------|------|-------------|
| **LightGBM** | `experiments/lightgbm_experiment.py` | Gradient boosting with 10x10 CV |
| **XGBoost** | `experiments/xgboost_experiment.py` | Regularized gradient boosting |
| **Random Forest** | `experiments/random_forest_experiment.py` | Ensemble with GridSearchCV |
| **Logistic Regression** | `experiments/logistic_regression_experiment.py` | Linear baseline with regularization |
| **SVM** | `experiments/svm_experiment.py` | Kernel-based classification |

### Evaluation Metrics
- Accuracy, Precision, Recall, F1-Score
- ROC-AUC with calibration curves
- Confusion matrices and precision-recall analysis

### Interpretability
- **SHAP** summary plots for feature attribution
- **t-SNE** embeddings for decision boundary visualization
- Feature importance rankings per model

### Deployment Pipeline
- **Hummingbird** converts sklearn/tree models to PyTorch
- **ONNX** export for cross-platform inference
- Batch prediction utilities

## Quick Start

```bash
# 1. Extract features from protocols
python batch_addr_feature_extractor.py

# 2. Merge and postprocess
python merge_postprocessor.py

# 3. Fuse with labeled dataset
python ml/fuse_eth_defi_features.py

# 4. Run ML experiments
cd model
python experiments/lightgbm_experiment.py
python experiments/xgboost_experiment.py
```

## Requirements

Key dependencies:
- Python 3.8+
- LightGBM, XGBoost, scikit-learn
- PyTorch (via Hummingbird)
- DuckDB, pandas, numpy
- SHAP, matplotlib, seaborn
- MLflow for experiment tracking

Install via:
```bash
pip install -r model/requirements.txt
```

## Project Structure

```
defi_fraud_detection/
├── data/                   # Data storage and connectors
├── EDA/                    # Exploratory data analysis
├── features/               # Feature engineering modules
├── ml/                     # Data fusion pipeline
├── model/                  # ML/DL models and experiments
│   ├── experiments/        # Model training scripts
│   ├── models/             # Core model utilities
│   └── utils/             # Visualization, data loading, export
└── utils/                  # Shared utilities
```
