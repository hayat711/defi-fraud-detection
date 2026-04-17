import pandas as pd
import numpy as np
from pathlib import Path

def fuse_eth_defi_features(
    kaggle_path="data/eth_fraud_dataset.csv",
    defi_path="data/features/enriched_address_features.parquet",
    output_path="data/final/fused_eth_defi_dataset.parquet",
    output_path_with_meta="data/final/fused_with_category.parquet"

):
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Load labeled Ethereum dataset
    eth_df = pd.read_csv(kaggle_path)
    eth_df["address"] = eth_df["Address"].str.lower()
    eth_df.drop(columns=["Address"], inplace=True)

    # Load DeFi enriched features
    defi_df = pd.read_parquet(defi_path)
    defi_df["address"] = defi_df["address"].str.lower()

    # Merge
    df = pd.merge(eth_df, defi_df, on="address", how="left")
    print("✅ Shape before filling NaNs:", df.shape)

    # Save version with metadata for EDA/statistics
    df.replace([np.inf, -np.inf], np.nan, inplace=True)
    df.fillna(0, inplace=True)

    # Force known object columns to safe string type
    for col in ["category", "protocol"]:
        if col in df.columns:
                df[col] = df[col].astype(str)
    df["category"] = df["category"].astype(str)
    df["protocol"] = df["protocol"].astype(str) 

    # ✅ Force all object-like columns to pure strings
    object_cols = df.select_dtypes(include='object').columns
    for col in object_cols:
        df[col] = df[col].astype(str)

    # ✅ Now safe to save
    df.to_parquet(output_path_with_meta, index=False)
    print(f"📊 Saved EDA version with category → {output_path_with_meta}")
    
    # Now clean version for ML: drop string/object columns
    ml_df = df.drop(columns=["address", "protocol", "category"], errors="ignore")

    for col in ml_df.select_dtypes(include=["float"]).columns:
        col_values = ml_df[col]
        if np.allclose(col_values.dropna() % 1, 0):
            ml_df[col] = col_values.astype("Int32")

    # Save ML-ready dataset
    ml_df.to_parquet(output_path, index=False)
    print(f"🎯 ML dataset saved → {output_path}")

if __name__ == "__main__":
    fuse_eth_defi_features()
