import torch
import mlflow
import time
import numpy as np
import pandas as pd
import tempfile
from pathlib import Path
import matplotlib.pyplot as plt
import logging
import warnings
import json

from typing import Dict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate
from xgboost import XGBClassifier

from hummingbird.ml import convert

from models.evaluation import evaluate_model
from utils.data_loader import load_data, split_data
from utils.feature_engineering import log_transform, scale_data
from utils.onnx_converter import save_model_as_onnx
from utils.results_logger import save_experiment_results, save_metrics_csv

from utils.visualization import (
    plot_calibration_curve, plot_confusion_matrix,
    plot_roc_curve, plot_feature_importances,
    plot_precision_recall_curve, plot_shap_summary, plot_tsne
)



warnings.filterwarnings("ignore", category=UserWarning)
logger = logging.getLogger(__name__)


def run_xgboost_mlflow(
        data_path: str = 'Data/fused_eth_defi_dataset.csv',
        target_column: str = 'FLAG',
        onnx_save_dir: str = 'onnx_models',
        n_splits: int = 10,
        n_repeats: int = 10,
        random_state: int = 42
) -> Dict[str, float]:
    """
    Optimized XGBoost experiment with MLflow and ONNX integration.
    """

    # 1. Load and preprocess data
    df = load_data(data_path)
    X_train, X_test, y_train, y_test = split_data(df, target_column)

    columns_to_transform = X_train.columns
    X_train = log_transform(X_train, columns_to_transform)
    X_test = log_transform(X_test, columns_to_transform)
    X_train_scaled, X_test_scaled = scale_data(X_train, X_test)

    feature_names = X_train.columns.tolist()

    # 2. Model parameters
    params = {
        "learning_rate": 0.2,
        "max_depth": 6,
        "n_estimators": 100,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "use_label_encoder": False,
        "eval_metric": "logloss",
        "random_state": random_state
    }

    # 3. Create pipeline
    model_pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('classifier', XGBClassifier(**params))
    ])
    model_pipeline.feature_names = feature_names

    with mlflow.start_run(run_name="xgboost_experiment"):
        # 4. Log parameters
        mlflow.log_params({
            **params,
            "n_splits": n_splits,
            "n_repeats": n_repeats,
            "random_state": random_state,
            "data_path": data_path
        })

        # 5. Cross-validation
        cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=random_state)
        cv_results = cross_validate(
            model_pipeline,
            X_train_scaled, y_train,
            cv=cv,
            scoring=['accuracy', 'f1', 'precision', 'recall', 'roc_auc'],
            return_train_score=False
        )

        # 6. Process CV results
        cv_metrics = {}
        for metric in ['accuracy', 'f1', 'precision', 'recall', 'roc_auc']:
            scores = cv_results[f'test_{metric}']
            cv_metrics[f'cv_{metric}_mean'] = np.mean(scores)
            cv_metrics[f'cv_{metric}_std'] = np.std(scores)

        # 7. Final training
        start_time = time.time()
        model_pipeline.fit(X_train_scaled, y_train)
        train_time = time.time() - start_time

        # 8. Evaluation
        test_metrics = evaluate_model(model_pipeline, X_test_scaled, y_test)
        test_metrics = {f'test_{k}': v for k, v in test_metrics.items()}

        # save number of params
        def count_xgb_splits(tree):
            """Recursively count the number of split nodes in an XGBoost tree."""
            if 'children' in tree:
                return 1 + sum(count_xgb_splits(child) for child in tree['children'])
            else:
                return 0

        xgb_model = model_pipeline.named_steps['classifier']
        booster = xgb_model.get_booster()
        tree_dump = booster.get_dump(dump_format='json')

        num_params = 0
        for tree_json in tree_dump:
            tree = json.loads(tree_json)
            num_params += count_xgb_splits(tree)

        print("num_param:✅✅✅✅✅ ", num_params)
        


        # 9. Save artifacts
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            # A. Save metrics
            final_metrics = {
                **cv_metrics,
                **test_metrics,
                "training_time": train_time,
                "num_params" : num_params,
            }
            pd.DataFrame.from_dict(final_metrics, orient='index', columns=['value'])\
                .to_csv(tmp_path/'metrics.csv')

            # B. Feature importance plot

            output_dir = Path("plots")
            output_dir.mkdir(parents=True, exist_ok=True)

            try:
                fig = plot_feature_importances(
                    model_pipeline.named_steps['classifier'].feature_importances_,
                    X_train.columns,
                    model_name='XGB'
                )
                fig.savefig(tmp_path/'feature_importance_xgb.png', bbox_inches='tight')
                fig.savefig(output_dir/'feature_importance_xgb.png',  bbox_inches='tight')
                plt.close(fig)
            except Exception as e:
                logger.error(f"Feature importance plot failed: {e}")

            mlflow.log_artifacts(tmp_path)

                        ####### Visiualization ######

            # SHAP visualization
            plot_shap_summary(model=model_pipeline.named_steps['classifier'],X_train=X_train ,save_path='./plots/xgb', model_type='tree')

            # t-SNE visualization 
            plot_tsne(X_train, y_train, title='XGB Feature Space Visualization', save_path='./plots/xgb')
            
            
            # Predictions
            y_pred = model_pipeline.predict(X_test_scaled)
            y_proba = model_pipeline.predict_proba(X_test_scaled)[:, 1]

            # Visualizations (except SHAP)
            figures = {
                "confusion_matrix_xgb.png": plot_confusion_matrix(y_test, y_pred, model_name='XGB'),
                "roc_curve_xgb.png": plot_roc_curve(y_proba=y_proba, y_test=y_test, model_name='XGB'),
                "precision_recall_curve_xgb.png": plot_precision_recall_curve(y_proba=y_proba, y_test=y_test, model_name='XGB'),
                "calibration_curve_xgb.png": plot_calibration_curve(y_proba=y_proba, y_test=y_test, model_name='XGB'),
            }

            for filename, fig in figures.items():
                try:
                    save_path = output_dir / filename
                    fig.savefig(save_path, bbox_inches='tight')
                    plt.close(fig)
                    print(f"Saved {filename} ✅")
                except Exception as e:
                    logger.error(f"Failed to save {filename}: {e}")



        # 10. Log metrics
        mlflow.log_metrics(final_metrics)

        # 11. Convert to ONNX
        try:
            torch_gbt = convert(
                model_pipeline,
                'torch',
                X_train_scaled[:1].astype(np.float32),
                extra_config={
                    'n_features': X_test_scaled.shape[1],
                    'test_input': X_train_scaled[:1].astype(np.float32)
                }
            )

            # Validate predictions
            sample_size = min(100, len(X_test_scaled))
            sample_indices = np.random.choice(len(X_test_scaled), sample_size, replace=False)
            diffs = 0
            for i in sample_indices:
                sample = X_test_scaled[i].reshape(1, -1).astype(np.float32)
                torch_pred = torch_gbt.predict(torch.tensor(sample))
                sk_pred = model_pipeline.predict(sample)
                diffs += int(torch_pred[0] != sk_pred[0])

            logger.info(f'Prediction differences: {diffs}/{sample_size}')
            print(f'Prediction differences: {diffs}/{sample_size}')

            dummy_input = torch.tensor(X_test_scaled[:1].astype(np.float32))
            if len(dummy_input.shape) == 1:
                dummy_input = dummy_input.unsqueeze(0)

            save_model_as_onnx(
                torch_gbt.model,
                "xgboost",
                dummy_input,
                save_dir=onnx_save_dir
            )

        except Exception as e:
            logger.error(f"ONNX conversion failed: {e}")
            mlflow.log_param("conversion_status", "failed")

        # 12. Manual saving for backup
        save_metrics_csv(final_metrics, model_name="xgboost")

        results = {
            'Model': 'XGBoost',
            'F1': test_metrics['test_f1_score'],
            'Recall': test_metrics['test_recall'],
            'Precision': test_metrics['test_precision'],
            'Accuracy': test_metrics['test_accuracy'],
            'Time taken': train_time,
            'ROC-AUC': test_metrics['test_roc_auc'],
            'Optimal Parameters': str(params)
        }
        save_experiment_results(results)

        return final_metrics
