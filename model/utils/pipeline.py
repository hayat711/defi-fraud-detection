#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Mon Jan 20 19:19:35 2025

@author: hayat
"""

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
import lightgbm as lgb
import xgboost as xgb 


# Define models
models = {
    "lightgbm": lgb.LGBMClassifier(learning_rate=0.2, num_leaves=20, max_depth=6, max_bin=300),
    "random_forest": RandomForestClassifier(n_estimators=100),
    "logistic_regression": LogisticRegression(max_iter=1000),
    "xgboost": xgb.XGBClassifier(learning_rate=0.2, max_depth=6, n_estimators=100),
}

# train and save models 
for model_name, model in models.items():
    run_model_pipline(model, model_name, X_train_scaled, X_test_scaled, y_train, y_test)