import pandas as pd
import numpy as np
from typing import Dict


class TemporalActivityFeatures:
    @staticmethod
    def calculate_temporal_features(df: pd.DataFrame) -> Dict[str, float]:
        """
        Extract advanced temporal features from transaction timestamps.
        Requires 'datetime' column (pd.Timestamp).
        """
        features = {}
        df = df.copy()

        if "datetime" not in df.columns:
            return features  # datetime should already be precomputed

        df = df.sort_values("datetime")
        time_diffs = df["datetime"].diff().dt.total_seconds().dropna()

        if len(time_diffs) == 0:
            return features

        # Median time between txs
        features["inter_tx_time_median"] = float(np.median(time_diffs))

        # Session detection (txs within 30 mins = same session)
        session_cutoff = 30 * 60  # 30 mins in seconds
        session_ids = (time_diffs > session_cutoff).cumsum()
        features["session_count"] = int(session_ids.nunique() + 1)

        # Burstiness score: std / mean of inter-tx times
        if time_diffs.mean() > 0:
            burstiness = time_diffs.std() / time_diffs.mean()
            features["burstiness_score"] = float(np.clip(burstiness, 0, 10))
        else:
            features["burstiness_score"] = 0.0

        return features
