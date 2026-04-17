import pandas as pd
from typing import Dict

class DeFiEventFeatures:
    # Mapping of event-type keywords to feature names
    EVENT_KEYWORDS = {
        "borrow": "borrow_count",
        "repay": "repay_count",
        "swap": "swap_count",
        "add": "add_liquidity_count",
        "remove": "remove_liquidity_count",
        "mint": "mint_nft_count",
        "flashloan": "flashloan_count"
    }

    @staticmethod
    def calculate_event_features(df: pd.DataFrame) -> Dict[str, int]:
        features = {v: 0 for v in DeFiEventFeatures.EVENT_KEYWORDS.values()}

        # Try to detect the event column
        event_col = next((c for c in df.columns if c.lower() in ["type", "action", "method", "event"]), None)
        if not event_col:
            return features  # No event-type column found

        events = df[event_col].astype(str).str.lower()

        for keyword, feat_name in DeFiEventFeatures.EVENT_KEYWORDS.items():
            features[feat_name] = events.str.contains(keyword).sum()

        return features
