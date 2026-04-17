import matplotlib.pyplot as plt
import numpy as np
import shap 
from sklearn.metrics import (
    roc_curve, auc,
    precision_recall_curve,
    confusion_matrix, ConfusionMatrixDisplay,
    RocCurveDisplay, PrecisionRecallDisplay,
)
from sklearn.manifold import TSNE 
from sklearn.calibration import calibration_curve




def plot_feature_importances(importances, feature_names, model_name):
    indices = np.argsort(importances)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.set_title(f"Ranked Feature Importance for {model_name}")
    ax.barh(range(len(importances)), importances[indices], align="center")
    ax.set_yticks(range(len(importances)))
    ax.set_yticklabels([feature_names[idx] for idx in indices])
    ax.set_xlabel("Importance")
    ax.set_ylabel("Features")
    plt.yticks(rotation=45, ha='right')
    fig.tight_layout()
    return fig 


def plot_confusion_matrix(y_ture, y_pred,model_name, save_path=None):
    cm = confusion_matrix(y_ture, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)
    disp.plot(ax=ax, cmap='Blues', colorbar=False)
    ax.set_title(f"Confusion Matrix for {model_name}")
    fig.tight_layout()
    return fig 


def plot_roc_curve(y_proba, y_test, model_name, save_path=None):
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(fpr, tpr, color='darkorange', lw=2, label=f'ROC AUC = {roc_auc:.2f}')
    ax.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    ax.set_xlim([0.0, 1.0])
    ax.set_ylim([0.0, 1.05])
    ax.set_xlabel('False Positive Rate')
    ax.set_ylabel('True Positive Rate')
    ax.set_title(f'Receiver Operating Characteristic for {model_name}')
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig
    

def plot_precision_recall_curve(y_proba, y_test, model_name, save_path=None):
    precision, recall, _ = precision_recall_curve(y_test, y_proba)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(recall, precision, color='purple', lw=2)
    ax.set_xlabel('Recall')
    ax.set_ylabel('Precision')
    ax.set_title(f'Precision-Recall Curve for {model_name}')
    ax.grid(True)
    fig.tight_layout()
    return fig 



def plot_calibration_curve(y_proba, y_test,model_name, n_bins=10,  save_path=None):
    prob_true, prob_pred = calibration_curve(y_test, y_proba, n_bins=n_bins)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.plot(prob_pred, prob_true, marker='o', label='Model')
    ax.plot([0, 1], [0, 1], linestyle='--', label='Perfectly Calibrated')
    ax.set_xlabel('Predicted Probability')
    ax.set_ylabel('True Probability in each bin')
    ax.set_title(f'Calibration Curve for {model_name}')
    ax.legend()
    ax.grid(True)
    fig.tight_layout()
    return fig


def _plot_shap_summary(model, X_train, save_path):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_train)

    # Create the SHAP bar plot and save it manually
    shap.summary_plot(shap_values, X_train, plot_type='bar', show=False)
    plt.tight_layout()
    plt.savefig(save_path, bbox_inches='tight')
    plt.close()


def _plot_tsne(X, y, title="t-SNE Visualization"):
    tsne = TSNE(n_components=2, random_state=42)
    X_2d = tsne.fit_transform(X)

    fig, ax = plt.subplots(figsize=(8, 6))
    scatter = ax.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap='viridis', alpha=0.7)
    legend = ax.legend(*scatter.legend_elements(), title="Classes")
    ax.add_artist(legend)
    ax.set_title(title)
    fig.tight_layout()
    return fig



def plot_shap_summary(model, X_train, save_path=None, model_type='tree', sample_index=0):
    """
    Generates:
    1. Beeswarm plot (global feature importance)
    2. Force plot (individual prediction explanation)
    """
    # Create explainer
    if model_type == 'tree':
        explainer = shap.TreeExplainer(model)
    elif model_type == 'linear':
        explainer = shap.LinearExplainer(model, X_train)
    else:
        explainer = shap.KernelExplainer(model.predict, shap.sample(X_train, 100))
    
    shap_values = explainer.shap_values(X_train)
    
    # === 1. Beeswarm Plot (Global) ===
    plt.figure()
    shap.summary_plot(shap_values, X_train, plot_type="dot", show=False)
    plt.title("Global Feature Impact (Beeswarm)")
    plt.yticks(rotation=45, ha='right')
    plt.tight_layout()
    if save_path:
        plt.savefig(f"{save_path}_beeswarm.png", bbox_inches='tight', dpi=300)
        plt.close()
    
    # === 2. Force Plot (Individual) ===
    sample = X_train.iloc[sample_index:sample_index+1]
    force_plot = shap.force_plot(
        explainer.expected_value,
        shap_values[sample_index],
        sample,
        matplotlib=True  # Set to False for interactive plot in notebooks
    )
    
    if save_path:
        
        # Save as PNG (static image)
        plt.figure()
        shap.plots.force(explainer.expected_value, shap_values[sample_index], sample)
        plt.title(f"Individual Prediction Explanation (Sample {sample_index})")
        plt.yticks(rotation=45, ha='left')
        plt.tight_layout()
        plt.savefig(f"{save_path}_force_plot.png", bbox_inches='tight', dpi=300)
        plt.close()

def plot_tsne(X, y, title="t-SNE Visualization", save_path=None):
    """
    Enhanced t-SNE visualization with proper labels and explanation
    
    What is t-SNE?
    - t-Distributed Stochastic Neighbor Embedding (t-SNE) is a 
      dimensionality reduction technique particularly good for
      visualizing high-dimensional data in 2D/3D while preserving
      local relationships between points.
      
    Why use it?
    - Reveals clusters and patterns in your data
    - Helps understand how separable classes are
    - Useful for checking model behavior in feature space
    """
    try:
        tsne = TSNE(n_components=2, random_state=42, perplexity=30)
        X_2d = tsne.fit_transform(X)

        plt.figure(figsize=(10, 8))
        scatter = plt.scatter(X_2d[:, 0], X_2d[:, 1], c=y, cmap='viridis', alpha=0.7)
        
        plt.title(title)
        plt.xlabel("t-SNE Dimension 1 (Relative Distance)")
        plt.ylabel("t-SNE Dimension 2 (Relative Distance)")
        
        legend = plt.legend(*scatter.legend_elements(),
                          title="Classes",
                          bbox_to_anchor=(1.05, 1),
                          loc='upper left')
        
        plt.colorbar(scatter, label="Class Probability")
        plt.grid(True, alpha=0.3)
        
        if save_path:
            plt.savefig(f"{save_path}_tsne_visualization.png", 
                       bbox_inches='tight', dpi=300)
            plt.close()
            
    except Exception as e:
        plt.close()
        print(f"t-SNE visualization error: {str(e)}")