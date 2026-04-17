import lightgbm as lgb
import mlflow
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt 
import tempfile
from pathlib import Path
from typing import Dict
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import RepeatedStratifiedKFold, cross_validate

from utils.data_loader import load_data, split_data
from utils.feature_engineering import log_transform, scale_data
from models.evaluation import evaluate_model
from utils.onnx_converter import save_model_as_onnx
from utils.results_logger import save_experiment_results, save_metrics_csv

from hummingbird.ml import convert
import torch
import logging
import warnings

from utils.visualization import (
    plot_calibration_curve, plot_confusion_matrix,
    plot_roc_curve, plot_feature_importances,
    plot_precision_recall_curve, plot_shap_summary,
    plot_tsne
)



# Put this right after your imports
warnings.filterwarnings("ignore", 
                       category=UserWarning,
                       message="X does not have valid feature names",
                       module="sklearn")

logger = logging.getLogger(__name__)

def run_lightgbm_mlflow(
        data_path: str = 'Data/fused_eth_defi_dataset.csv',
        target_column: str = 'FLAG',
        onnx_save_dir: str = 'onnx_models',
        n_splits: int = 10,
        n_repeats: int = 10,
        random_state: int = 42
) -> Dict[str, float]:
    """
    Optimized LightGBM experiment with MLflow integration and consistent scaling.
    """
    # Load and preprocess data
    df = load_data(data_path)
    X_train, X_test, y_train, y_test = split_data(df, target_column)

    # Apply log transform
    columns_to_transform = X_train.columns
    X_train = log_transform(X_train, columns_to_transform)
    X_test = log_transform(X_test, columns_to_transform)

    # Scale data (using your existing scale_data function)
    X_train_scaled, X_test_scaled = scale_data(X_train, X_test)

    # Model parameters
    params = {
        "learning_rate": 0.2,
        "num_leaves": 20,
        "max_depth": 6,
        "max_bin": 300,
        "bagging_freq": 1,  # Not using subsample_freq
        "feature_fraction": 0.95,  # Not using colsample_bytree
        "random_state": random_state,
        "verbose": -1  # Silence LightGBM output
    }

    feature_names = X_train.columns.tolist()

    # Create pipeline with scaler and classifier
    model_pipeline = Pipeline([
        ('scaler', StandardScaler()),  # Will be fitted but we'll use pre-scaled data
        ('classifier', lgb.LGBMClassifier(**params))
    ])

    model_pipeline.feature_names = feature_names 

    with mlflow.start_run(run_name="lightgbm_experiment"):
        # 1. Log all parameters
        mlflow.log_params({
            **params,
            "n_splits": n_splits,
            "n_repeats": n_repeats,
            "random_state": random_state,
            "data_path": data_path
        })

        # 2. Cross-validation
        cv = RepeatedStratifiedKFold(
            n_splits=n_splits,
            n_repeats=n_repeats,
            random_state=random_state
        )

        cv_results = cross_validate(
            model_pipeline,
            X_train_scaled, y_train,  # Using pre-scaled data
            cv=cv,
            scoring=['accuracy', 'f1', 'precision', 'recall', 'roc_auc'],
            return_train_score=False
        )

        # 3. Process CV metrics
        cv_metrics = {}
        for metric in ['accuracy', 'f1', 'precision', 'recall', 'roc_auc']:
            scores = cv_results[f'test_{metric}']
            cv_metrics[f'cv_{metric}_mean'] = np.mean(scores)
            cv_metrics[f'cv_{metric}_std'] = np.std(scores)

        # 4. Final training and evaluation
        start_time = time.time()
        model_pipeline.fit(X_train_scaled, y_train)  # Using pre-scaled data
        train_time = time.time() - start_time

        test_metrics = evaluate_model(model_pipeline, X_test_scaled, y_test)
        test_metrics = {f'test_{k}': v for k, v in test_metrics.items()}

        # add number of Params
        def count_splits(node):
            if 'left_child' in node and 'right_child' in node:
                return 1 + count_splits(node['left_child']) + count_splits(node['right_child'])
            else:
                return 0

        lgb_model = model_pipeline.named_steps['classifier']
        booster = lgb_model.booster_

        tree_info = booster.dump_model()['tree_info']
        num_params = sum(count_splits(tree['tree_structure']) for tree in tree_info)

        print("num_param:✅✅✅✅✅ ", num_params)


        # 5. Create and log all artifacts
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)
            
            # A. Save metrics
            final_metrics = {
                **cv_metrics,
                **test_metrics,
                "training_time": train_time,
                "num_params": num_params,
            }
            pd.DataFrame.from_dict(final_metrics, orient='index', columns=['value'])\
                .to_csv(tmp_path/'metrics.csv')
            
            # B. Save feature importance

            output_dir = Path("plots")
            output_dir.mkdir(parents=True, exist_ok=True)

            try:
                fig = plot_feature_importances(
                    model_pipeline.named_steps['classifier'].feature_importances_,
                    X_train.columns,
                    model_name='LGBM'
                )
                fig.savefig(tmp_path/'feature_importance_lgbm.png', bbox_inches='tight')
                fig.savefig(output_dir/'feature_importance_lgbm.png', bbox_inches='tight')
                plt.close(fig)
            except Exception as e:
                logger.error(f"Feature importance failed: {e}")
            
            mlflow.log_artifacts(tmp_dir)

            ####### Visiualization ######

            # SHAP visualization
            plot_shap_summary(model=model_pipeline.named_steps['classifier'],X_train=X_train ,save_path='./plots/lgbm', model_type='tree')

            # t-SNE visualization 
            plot_tsne(X_train, y_train, title='LightGBM Feature Space Visualization', save_path='./plots/lgbm')
            
            # Predictions
            y_pred = model_pipeline.predict(X_test_scaled)
            y_proba = model_pipeline.predict_proba(X_test_scaled)[:, 1]

            # Visualizations (except SHAP)
            
            figures = {
                "confusion_matrix_lgbm.png": plot_confusion_matrix(y_test, y_pred, model_name='LGBM'),
                "roc_curve_lgbm.png": plot_roc_curve(y_proba=y_proba, y_test=y_test, model_name='LGBM'),
                "precision_recall_curve_lgbm.png": plot_precision_recall_curve(y_proba=y_proba, y_test=y_test, model_name='LGBM'),
                "calibration_curve_lgbm.png": plot_calibration_curve(y_proba=y_proba, y_test=y_test,model_name='LGBM'),
            }

            for filename, fig in figures.items():
                try:
                    save_path = output_dir / filename
                    fig.savefig(save_path, bbox_inches='tight')
                    plt.close(fig)
                    print(f"Saved {filename} ✅")
                except Exception as e:
                    logger.error(f"Failed to save {filename}: {e}")
            


        # 6. Log metrics to MLflow
        mlflow.log_metrics(final_metrics)

        # 7. Model serialization
        # input_example = X_train[:1].copy()
        # signature = infer_signature(input_example, model_pipeline.predict(input_example))

        # mlflow.sklearn.log_model(
        #     model_pipeline,
        #     "model",
        #     signature=signature,
        #     input_example=input_example
        # )
        # mlflow.sklearn.log_model(model_pipeline, "model")

        # 8. Convert to ONNX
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

            # Save ONNX model
            dummy_input = torch.tensor(X_test_scaled[:1].astype(np.float32))
            if len(dummy_input.shape) == 1:
                dummy_input = dummy_input.unsqueeze(0)
                
            save_model_as_onnx(
                torch_gbt.model,
                "lightgbm",
                dummy_input,
                save_dir=onnx_save_dir
            )

        except Exception as e:
            logger.error(f"Conversion failed: {str(e)}")
            mlflow.log_param("conversion_status", "failed")

        #### Manual LOGGING ####
        final_metrics = {**cv_metrics, **test_metrics, "training_time": train_time}
        save_metrics_csv(final_metrics, model_name="lightgbm")

        results = {
            'Model': 'LightGBM',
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