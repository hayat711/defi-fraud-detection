import pandas as pd
from typing import Dict

class LendingFeatures:
    @staticmethod
    def calculate_lending_features(df: pd.DataFrame) -> Dict[str, float]:
        features = {}
        cols = df.columns.str.lower()

        # Normalize column names
        df.columns = cols

        # Flashloan detection
        if 'tx_type' in df.columns:
            flashloan_tx = df[df['tx_type'].str.lower().str.contains("flash", na=False)]
            features['flashloan_usage_count'] = len(flashloan_tx)

        # Borrow/Repay Ratio (already computed but more robust fallback)
        if 'type' in df.columns:
            type_counts = df['type'].str.lower().value_counts()
            borrows = type_counts.get("borrow", 0)
            repays = type_counts.get("repay", 0)
            features['borrow_repay_ratio'] = borrows / (repays + 1)

        # Health factor (if exists)
        for col in df.columns:
            if "health" in col and df[col].dtype != object:
                df[col] = pd.to_numeric(df[col], errors="coerce")
                features["health_factor_avg"] = df[col].mean()
                features["health_factor_min"] = df[col].min()
                break

        return features
