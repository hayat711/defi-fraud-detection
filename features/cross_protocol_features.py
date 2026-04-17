import pandas as pd

class CrossProtocolFeatures:
    @staticmethod
    def enrich_cross_protocol_features(df: pd.DataFrame) -> pd.DataFrame:
        # Group by address
        grouped = df.groupby("address")

        results = []
        for addr, group in grouped:
            feat = {}
            feat["address"] = addr
            feat["protocol_hop_count"] = group["protocol"].nunique()
            feat["category_diversity"] = group["category"].nunique()
            feat["is_multi_domain_user"] = int(feat["category_diversity"] > 1)
            feat["avg_tx_per_protocol"] = group["tx_count"].mean()
            feat["dominant_protocol"] = group["protocol"].value_counts().idxmax()
            results.append(feat)

        return pd.DataFrame(results)
