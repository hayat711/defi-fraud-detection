from typing import Dict, List
import pandas as pd

class ProtocolLevelFeatures:
    @staticmethod
    def calculate_protocol_stats(protocols_seen: List[str], categories_seen: List[str]) -> Dict[str, int]:
        """Compute protocol count and category diversity."""
        return {
            "protocol_count": len(set(protocols_seen)),
            "category_diversity": len(set(categories_seen))
        }

    @staticmethod
    def calculate_fee_efficiency(df: pd.DataFrame) -> Dict[str, float]:
        """Compute gas cost per ETH moved (or token equivalent)."""
        gas_col = next((c for c in df.columns if c in ["gas_price", "gasPrice"]), None)
        value_col = next((c for c in df.columns if c in ["value", "amount"]), None)

        if gas_col and value_col:
            gas_used = pd.to_numeric(df[gas_col], errors="coerce").fillna(0).sum()
            value_transferred = pd.to_numeric(df[value_col], errors="coerce").fillna(0).sum()
            if value_transferred > 0:
                return {"fee_efficiency": gas_used / value_transferred}
        return {"fee_efficiency": 0.0}
