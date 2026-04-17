from experiments.lightgbm_experiment import run_lightgbm_mlflow
from experiments.logistic_regression_experiment import run_logistic_regression
from experiments.random_forest_experiment import run_rf
from experiments.svm_experiment import run_svm
from experiments.xgboost_experiment import run_xgboost_mlflow

def main():
    results = {}
    results['lightgbm'] = run_lightgbm_mlflow()
    # results['Logistic Regression'] = run_logistic_regression()
    # results['XGBoost'] = run_xgboost_mlflow()
    # results['SVM'] = run_svm()
    # results['Random Forest'] = run_rf()
    
    print(results)

if __name__ == "__main__":
    main()
