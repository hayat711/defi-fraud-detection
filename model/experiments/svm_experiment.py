import numpy as np
import matplotlib.pyplot as plt 
import time
import tempfile
from pathlib import Path
import mlflow
import pandas as pd
import logging
import torch
from hummingbird.ml import convert
from sklearn.svm import SVC
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from utils.data_loader import load_data, split_data
from utils.feature_engineering import log_transform, standardize_data
from models.evaluation import evaluate_model
from utils.onnx_converter import save_model_as_onnx
from utils.results_logger import save_experiment_results, save_metrics_csv
from utils.visualization import plot_feature_importances, plot_shap_summary, plot_tsne

logger = logging.getLogger(__name__)

def run_svm(
    data_path: str = 'Data/fused_eth_defi_dataset.csv',
    target_column='FLAG',
    onnx_save_dir='onnx_models',
    n_splits=10,
    n_repeats=10,
    random_state=42
):
    df = load_data(data_path)
    X_train, X_test, y_train, y_test = split_data(df, target_column)

    # Preprocessing
    columns_to_transform = X_train.columns
    X_train = log_transform(X_train, columns_to_transform)
    X_test = log_transform(X_test, columns_to_transform)

    X_train_scaled, X_test_scaled = standardize_data(X_train, X_test)

    # Model & params
    params = {
        "C": 1.0,
        "kernel": "rbf",
        "gamma": "scale",
        "probability": True,
        "random_state": random_state
    }

    model = SVC(**params)

    with mlflow.start_run(run_name="svm_experiment"):
        # Log parameters
        mlflow.log_params({**params, "data_path": data_path, "n_splits": n_splits, "n_repeats": n_repeats})

        # Cross-validation
        cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
        cv_results = cross_validate(
            model,
            X_train_scaled, y_train,
            cv=cv,
            scoring=['accuracy', 'f1', 'precision', 'recall', 'roc_auc'],
            return_train_score=False
        )

        cv_metrics = {
            f"cv_{metric}_mean": np.mean(cv_results[f"test_{metric}"])
            for metric in ['accuracy', 'f1', 'precision', 'recall', 'roc_auc']
        }
        cv_metrics.update({
            f"cv_{metric}_std": np.std(cv_results[f"test_{metric}"])
            for metric in ['accuracy', 'f1', 'precision', 'recall', 'roc_auc']
        })

        # Train on full data
        start_time = time.time()
        model.fit(X_train_scaled, y_train)
        train_time = time.time() - start_time

        test_metrics = evaluate_model(model, X_test_scaled, y_test)
        test_metrics = {f'test_{k}': v for k, v in test_metrics.items()}

        final_metrics = {**cv_metrics, **test_metrics, "training_time": train_time}

        #  Save feature importance

        output_dir = Path("plots")
        output_dir.mkdir(parents=True, exist_ok=True)

        try:
            fig = plot_feature_importances(
                model.named_steps['classifier'].feature_importances_,
                X_train.columns,
                model_name='SVM'
            )
            fig.savefig(tmp_path/'feature_importance_svm.png', bbox_inches='tight')
            fig.savefig(output_dir/'feature_importance_svm.png', bbox_inches='tight')
            plt.close(fig)
        except Exception as e:
            logger.error(f"Feature importance failed: {e}")

        
        ### Visualization

        
        num_params = sum(model.n_support_)  # Total number of support vectors

        final_metrics['num_params'] = num_params
        mlflow.log_metric('num_params', num_params)

        print("num sum SVM: ✅✅✅✅ ", num_params)

        # SHAP visualization
        plot_shap_summary(model=model,X_train=X_train_scaled ,save_path='./plots/svm', model_type='linear')

        # t-SNE visualization 
        plot_tsne(X_train, y_train, title='SVM Feature Space Visualization', save_path='./plots/svm')
            
            
        # Save metrics as artifacts
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            pd.DataFrame.from_dict(final_metrics, orient='index', columns=['value']) \
                .to_csv(tmp_path / 'metrics.csv')
            mlflow.log_artifacts(tmp_path)

        mlflow.log_metrics(final_metrics)

        # Convert to ONNX with Hummingbird
        try:
            torch_model = convert(model, 'torch', X_train_scaled[:1].astype(np.float32))

            # Compare predictions
            diffs = 0
            sample_size = min(100, len(X_test_scaled))
            sample_indices = np.random.choice(len(X_test_scaled), sample_size, replace=False)

            for i in sample_indices:
                sample = X_test_scaled[i].reshape(1, -1).astype(np.float32)
                torch_pred = torch_model.predict(torch.tensor(sample))
                sk_pred = model.predict(sample)
                diffs += int(torch_pred[0] != sk_pred[0])

            logger.info(f'Prediction differences: {diffs}/{sample_size}')
            print(f'Prediction differences: {diffs}/{sample_size}')

            dummy_input = torch.tensor(X_test_scaled[:1].astype(np.float32))
            if len(dummy_input.shape) == 1:
                dummy_input = dummy_input.unsqueeze(0)

            save_model_as_onnx(
                torch_model.model,
                "svm",
                dummy_input,
                save_dir=onnx_save_dir
            )

        except Exception as e:
            logger.error(f"ONNX conversion failed: {e}")
            mlflow.log_param("conversion_status", "failed")

        # Manual logging
        save_metrics_csv(final_metrics, model_name="svm")

        results = {
            'Model': 'SVM',
            'F1': test_metrics['test_f1_score'],
            'Recall': test_metrics['test_recall'],
            'Precision': test_metrics['test_precision'],
            'Accuracy': test_metrics['test_accuracy'],
            'Time taken': round(train_time, 2),
            'ROC-AUC': test_metrics['test_roc_auc'],
            'Optimal Parameters': str(params)
        }
        save_experiment_results(results)

        return final_metrics
