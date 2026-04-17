import pandas as pd
from typing import Dict

class NFTFeatures:
    @staticmethod
    def calculate_nft_features(df: pd.DataFrame) -> Dict[str, float]:
        features = {}
        if "tx_type" in df.columns:
            buys = df[df["tx_type"] == "buy"]
            sells = df[df["tx_type"] == "sell"]
            features["buy_sell_ratio"] = len(buys) / (len(sells) + 1)
        return features
