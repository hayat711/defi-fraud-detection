# DeFi Fraud Detection Summary

**심사 항목: 데이터사이언스 공통 (Data Science Common)**

본 프로젝트는 탈중앙화 금융(DeFi) 프로토콜 내의 사기 행위를 탐지하기 위한 엔드투엔드(End-to-End) 파이프라인입니다. Python, SQL(DuckDB), Pandas를 활용하여 대용량 블록체인 데이터로부터 50여 개의 행동 지표(트랜잭션 통계, 대출 지표, 시간적 패턴 등)를 추출하는 Feature Engineering을 수행했습니다.

추출된 데이터는 LightGBM, XGBoost, Random Forest 등의 다양한 머신러닝 모델을 통해 학습되며, MLflow를 활용하여 실험 결과를 체계적으로 추적하고 재현성을 확보했습니다. 또한, 학습된 모델을 PyTorch 및 ONNX 포맷으로 변환하여 프로덕션 배포가 가능한 파이프라인을 구축함으로써, 데이터 처리, 모델링, 환경 구축에 이르는 전반적인 데이터사이언스 역량을 입증합니다.
