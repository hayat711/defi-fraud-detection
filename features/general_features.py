import pandas as pd
from typing import Dict
from scipy.stats import entropy

STABLECOINS = {"usdc", "usdt", "dai", "tusd", "usdp"}

class GeneralFeatures:
    @staticmethod
    def calculate_general_features(df: pd.DataFrame) -> Dict[str, float]:
        features = {}

        # Unique transaction types (e.g., swap, deposit, borrow)
        if "tx_type" in df.columns:
            tx_types = df["tx_type"].dropna().astype(str).str.lower()
            features["protocol_activity_score"] = tx_types.nunique()

            # Shannon entropy of tx_type usage
            type_counts = tx_types.value_counts(normalize=True)
            features["tx_type_entropy"] = entropy(type_counts)

        # Address age
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
            df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
            if df["datetime"].notna().any():
                first = df["datetime"].min()
                features["address_aging_days"] = (pd.Timestamp.utcnow() - first.tz_localize('UTC')).days


                # Time entropy — entropy of hours used
                hours = df["datetime"].dt.hour.value_counts(normalize=True)
                features["tx_time_entropy"] = entropy(hours)

        return features


    @staticmethod
    def _calculate_burstiness_score(df: pd.DataFrame) -> float:
        '''
        Definition: How uneven or spiky an address’s activity is over time
        → Fraud and exploit accounts usually show sharp bursts of activity (vs. regular users)
        '''
        
        if "timestamp" not in df.columns:
                return 0.0
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"]).copy()
        if len(df) < 2:
                return 0.0
        timestamps = df["timestamp"].sort_values()
        time_diffs = timestamps.diff().dropna()
        if time_diffs.std() == 0:
                return 0.0
        burstiness = time_diffs.std() / time_diffs.mean()
        return float(burstiness)
    
    
    @staticmethod
    def _calculate_stablecoin_ratio(df: pd.DataFrame) -> float:
        if "token" not in df.columns:
                return 0.0 
        
        tokens = df["token"].astype(str).str.lower()
        stable = tokens.isin(STABLECOINS).sum() 
        return stable / len(tokens) if len(tokens) > 0 else 0.0 
    

    @staticmethod
    def _calculate_session_count(df: pd.DataFrame, threshold_secs: int = 1800) -> int:
        '''
        Definition: Count of active sessions — a session is a cluster of transactions within 30 minutes
        Why: Humans tend to have sessioned activity, bots don’t
        '''

        if "timestamp" not in df.columns:
            return 0
        df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
        df = df.dropna(subset=["timestamp"]).copy()
        df["datetime"] = pd.to_datetime(df["timestamp"], unit="s", errors="coerce")
        df = df.sort_values("datetime")
        diffs = df["datetime"].diff().dt.total_seconds().dropna()
        session_breaks = (diffs > threshold_secs).sum()
        return int(session_breaks + 1)
