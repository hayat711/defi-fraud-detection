import pandas as pd
from typing import Dict

class DEXFeatures:
    @staticmethod
    def calculate_dex_features(df: pd.DataFrame) -> Dict[str, float]:
        features = {}
        # Feature 1: Add/Remove Liquidity Ratio
        if "tx_type" in df.columns:
            adds = df[df["tx_type"] == "add_liquidity"]
            removes = df[df["tx_type"] == "remove_liquidity"]
            features["liquidity_add_remove_ratio"] = len(adds) / (len(removes) + 1)

        return features
