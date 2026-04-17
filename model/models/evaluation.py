# -*- coding: utf-8 -*-

from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, precision_score, recall_score

def evaluate_model(model, X_test, y_test) -> dict:
    # Check if the model supports probabilities
    if not hasattr(model, 'predict_proba'):
        raise ValueError("Model must implement predict_proba() for ROC-ACU calculation")
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:,1] # Get probabilities for positive class

    return  {
        'accuracy': accuracy_score(y_test, y_pred),
        'f1_score': f1_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_proba)
        
    }


