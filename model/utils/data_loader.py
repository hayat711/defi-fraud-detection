# Data loading utilities
import pandas as pd
from sklearn.model_selection import train_test_split

def load_data(filepath):
    df = pd.read_csv(filepath)
    
    df.columns = df.columns.str.strip()
    return df

def split_data(df, target_col, test_size=0.3, random_state=42):
    X = df.drop(columns=['dominant_protocol',target_col])
    y = df[target_col]
    return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)



