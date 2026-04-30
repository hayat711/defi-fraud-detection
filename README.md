# DeFi Fraud Detection

A comprehensive machine learning and deep learning framework for detecting fraudulent activities in Decentralized Finance (DeFi) protocols.

## 심사 평가 항목: 데이터사이언스 공통 (Evaluation Criteria: Data Science Common)

This project focuses on demonstrating core data science competencies, specifically in designing a robust **Data Pipeline (Ingestion -> Preprocessing -> Storing -> Loading -> Transforming)** and implementing end-to-end machine learning/deep learning modeling. 

> For complete project documentation, setup instructions, and architecture diagrams, please refer to the [Original README.md](README_detailed.md).

### 🎯 Core Data Science Pipeline (Data Lifecycle)

To ensure stable, reproducible, and scalable model training, the entire lifecycle of large-scale blockchain data was systematically engineered:

1. **Data Ingestion**
   - **Cross-Protocol Extraction**: Extracted raw, heterogeneous transaction data from multiple decentralized finance sectors, including Decentralized Exchanges (Uniswap, SushiSwap), Lending platforms (Aave, Compound), and NFT marketplaces.
   - **Automated Discovery**: Implemented automated data discovery mechanisms to pull transaction logs, events, and smart contract interactions efficiently.

2. **Data Preprocessing**
   - **Format Standardization**: Unified disparate and highly irregular blockchain data structures into a standardized schema suitable for tabular analysis.
   - **Data Cleansing**: Rigorously handled missing transaction records, failed executions, and anomalous outliers (e.g., flashloan anomalies) to maintain dataset integrity.

3. **Data Storing**
   - **OLAP Database Management**: Utilized **DuckDB** as a highly efficient, lightweight analytical database. This allowed for fast, SQL-based aggregation and management of both the massive raw transaction logs and intermediate computed states without the overhead of a traditional database server.

4. **Data Loading**
   - **Memory Optimization**: Leveraged **Pandas** and **Numpy** vectorized operations to optimize the data loading process from DuckDB into Python's memory space. This completely eliminated memory bottlenecks during the transition from the storage layer to the feature engineering layer.

5. **Data Transforming & Modeling**
   - **Advanced Feature Engineering**: Transformed raw data into over 50 sophisticated behavioral indicators, such as temporal burstiness, session frequencies, flashloan utilization rates, and protocol-specific health factors.
   - **ML/DL Modeling & MLOps**: Trained and cross-validated multiple models including LightGBM, XGBoost, Random Forest, and SVM. Used **MLflow** for comprehensive experiment tracking and hyperparameter tuning. Finally, utilized **Hummingbird** to compile Scikit-learn/Tree models into **PyTorch** tensor computations for accelerated production inference, exporting the final models to **ONNX**.

---

## Technical Stack
- **Data Processing**: Python, DuckDB, SQL, Pandas, Numpy
- **Machine Learning**: PyTorch, Scikit-learn, LightGBM, XGBoost, SHAP
- **MLOps**: MLflow, ONNX, Hummingbird
