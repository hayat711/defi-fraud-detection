# -*- coding: utf-8 -*-
# handles preoprocessing, scaling and transformation

import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

def log_transform(df, columns):
    for c in columns:
        df[c] = df[c].apply(lambda x: np.log(x) if x > 0 else 0)
    return df

def scale_data(X_train, X_test):
    scaler = MinMaxScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled

def standardize_data(X_train, X_test):
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return X_train_scaled, X_test_scaled