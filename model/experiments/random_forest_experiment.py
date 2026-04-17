import os
import time
import mlflow
import torch
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
import tempfile
import pandas as pd
from sklearn.tree import export_text

from hummingbird.ml import convert
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import plot_tree
from sklearn.model_selection import GridSearchCV
from sklearn.metrics import roc_auc_score

from utils.data_loader import load_data, split_data
from utils.feature_engineering import log_transform, scale_data
from models.evaluation import evaluate_model
from utils.visualization import plot_feature_importances, plot_shap_summary, plot_tsne
from utils.onnx_converter import save_model_as_onnx
from utils.results_logger import save_experiment_results, save_metrics_csv


def run_rf(
        data_path: str = 'Data/fused_eth_defi_dataset.csv', 
        target_column='FLAG', onnx_save_dir='onnx_models'):
    """
    Runs the Random Forest experiment with MLflow tracking.
    """
    experiment_name = "RandomForest_Experiment"
    mlflow.set_experiment(experiment_name)

    with mlflow.start_run(run_name="RF_Run"):

        # Load and preprocess data
        df = load_data(data_path)
        X_train, X_test, y_train, y_test = split_data(df, target_column)

        columns_to_transform = X_train.columns
        X_train = log_transform(X_train, columns_to_transform)
        X_test = log_transform(X_test, columns_to_transform)

        X_train_scaled, X_test_scaled = scale_data(X_train, X_test)

        # Hyperparameter grid
        param_grid = {
            'max_depth': [3, 5, 10],
            'min_samples_leaf': [5, 10, 20],
            'n_estimators': [50, 100, 150]
        }
        mlflow.log_params({f'param_grid_{k}': str(v) for k, v in param_grid.items()})

        rf = RandomForestClassifier()
        start_time = time.time()

        grid_search = GridSearchCV(rf, param_grid=param_grid, cv=5, scoring='accuracy', n_jobs=-1)
        grid_search.fit(X_train_scaled, y_train)

        best_rf = grid_search.best_estimator_
        best_params = grid_search.best_params_

        end_time = time.time()
        duration = round(end_time - start_time, 2)

        mlflow.log_params(best_params)
        print("Best parameters:", best_params)
        print(f"Training time: {duration} seconds")


        # Evaluation
        metrics = evaluate_model(best_rf, X_test_scaled, y_test)
        y_pred_proba = best_rf.predict_proba(X_test_scaled)[:, 1]
        roc_auc = roc_auc_score(y_test, y_pred_proba)

        # Logging metrics
        metrics['roc_auc'] = roc_auc
        metrics['training_time'] = duration
        mlflow.log_metrics(metrics)

        # 5. Create and log all artifacts
        with tempfile.TemporaryDirectory() as tmp_dir:
            tmp_path = Path(tmp_dir)

            # A. Save metrics
            final_metrics = {
                **metrics,
                "training_time": duration
            }
            pd.DataFrame.from_dict(final_metrics, orient='index', columns=['value'])\
                .to_csv(tmp_path/'metrics.csv')
            
            save_metrics_csv(final_metrics, model_name="Random Forest")
            
            # B. Save feature importance

            output_dir = Path("plots")
            output_dir.mkdir(parents=True, exist_ok=True)

            if hasattr(best_rf, "feature_importances_"):
                feat_importances = best_rf.feature_importances_
                
                fig = plot_feature_importances(feat_importances, X_train.columns, model_name='Random Forest')
                fig.savefig(output_dir/'feature_importance_rf.png', bbox_inches='tight')
                plt.close(fig)
                
                mlflow.log_artifact(tmp_path)
                print("Feature importances logged.")
            else:
                print("Feature importances not available.")

            # SHAP visualization
            # plot_shap_summary(model=rf,X_train=X_train ,save_path='./plots/rf', model_type='tree')

            # t-SNE visualization 
            # plot_tsne(X_train, y_train, title='RF Feature Space Visualization', save_path='./plots/rf')
            

            # PLOT TREE

            # Get the first tree from the best Random Forest
            best_tree = best_rf.estimators_[0]

            # Option A: Text Representation (Perfect for research papers)
            tree_rules = export_text(
                best_tree, 
                feature_names=list(X_train.columns),
                max_depth=1,  # Limit depth for readability
                spacing=1
            )
            print(tree_rules)

            # Save to file
            with open('plots/rf_tree_rules.txt', 'w') as f:
                f.write(tree_rules)
            # mlflow.log_artifact('plots/rf_tree_rules.txt')

            # Option B: Visual Plot (Simplified)
            plt.figure(figsize=(20, 10))
            plot_tree(
                best_tree,
                feature_names=X_train.columns,
                class_names=['Legit', 'Fraud'],  # Use your target classes
                filled=True,
                rounded=True,
                max_depth=3,  # Critical for readability
                proportion=True,
                fontsize=8
            )
            plt.savefig('plots/rf_tree_simplified.png', dpi=300, bbox_inches='tight')
            # mlflow.log_artifact('plots/rf_tree_simplified.png')

            # Plot and log first tree
            tree_fig = plt.figure(figsize=(12, 8))
            plot_tree(best_rf.estimators_[0], feature_names=X_train.columns, filled=True)
            tree_path = "plots/rf_tree.png"
            tree_fig.savefig(tree_path)
            mlflow.log_artifact(tmp_path)

            mlflow.log_artifacts(tmp_dir)

        # Save results to CSV
        results = {
            'Model': 'Random Forest',
            'F1': metrics['f1_score'],
            'Recall': metrics['recall'],
            'Precision': metrics['precision'],
            'Accuracy': metrics['accuracy'],
            'Time taken': duration,
            'ROC-AUC': round(roc_auc, 4),
            'Optimal Parameters': str(best_params)
        }
        save_experiment_results(results)
        
        
        
        
        
        # Convert to Torch using Hummingbird
        torch_rf = convert(best_rf, 'torch', X_train_scaled[:1], extra_config={'n_features': X_test.shape[1]})
        print("Hummingbird torch model:", torch_rf)

        # Test prediction equivalence
        diffs = 0
        for i in range(len(X_test)):
            torch_pred = torch_rf.predict(torch.tensor(X_test_scaled[i].reshape(1, -1), dtype=torch.float32))
            sk_pred = best_rf.predict(X_test_scaled[i].reshape(1, -1))
            if torch_pred[0] != sk_pred[0]:
                diffs += 1
        print("Prediction mismatches:", diffs)

        # Save ONNX
        dummy_input = torch.tensor(X_test_scaled[:1], dtype=torch.float32)
        onnx_model_path = save_model_as_onnx(torch_rf.model, "RandomForest", dummy_input, save_dir=onnx_save_dir)
        mlflow.log_artifact(onnx_model_path)

        mlflow.end_run()
