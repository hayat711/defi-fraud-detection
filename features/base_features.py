import pandas as pd
from typing import Dict
from .general_features import GeneralFeatures

class TransactionalFeatures:
    @staticmethod
    def calculate_all_features(df: pd.DataFrame, address: str) -> Dict[str, float]:
        features = {
            "address": address,
            "tx_count": len(df),
            "failed_tx_ratio": TransactionalFeatures._calculate_failed_tx_ratio(df),
        }

        if "timestamp" in df.columns:
            df = df.copy()
            df["timestamp"] = pd.to_numeric(df["timestamp"], errors="coerce")
            df["datetime"] = pd.to_datetime(df["timestamp"], unit='s', errors='coerce')

            time_features = TransactionalFeatures._calculate_temporal_features(df)
            features.update(time_features)

            # New features 
            # burstiness & session count 
            features["burstiness_score"] = GeneralFeatures._calculate_burstiness_score(df)
            features["session_count"] = GeneralFeatures._calculate_session_count(df)
            features["stablecoin_ratio"] = GeneralFeatures._calculate_stablecoin_ratio(df)

        # Value transfer
        value_col = next((c for c in df.columns if c in ["value", "amount"]), None)
        if value_col:
            features.update(TransactionalFeatures._calculate_value_features(df, value_col))

        # Gas usage
        gas_col = next((c for c in df.columns if c in ["gas_price", "gasPrice"]), None)
        if gas_col:
            features.update(TransactionalFeatures._calculate_gas_features(df, gas_col))

        return features

    @staticmethod
    def _calculate_failed_tx_ratio(df: pd.DataFrame) -> float:
        if "status" in df.columns:
            fails = (df["status"] == 0).sum()
            return fails / len(df) if len(df) > 0 else 0.0
        return 0.0

    @staticmethod
    def _calculate_temporal_features(df: pd.DataFrame) -> Dict[str, float]:
        features = {}
        if df["datetime"].notna().sum() < 2:
            return features

        df_sorted = df.sort_values("datetime")
        active_days = df["datetime"].dt.date.nunique()
        features["active_days"] = active_days

        if active_days > 0:
            features["tx_frequency"] = len(df) / active_days

        # Median time between txs
        time_deltas = df_sorted["datetime"].diff().dt.total_seconds().dropna()
        if not time_deltas.empty:
            features["time_between_tx_median"] = time_deltas.median()

        return features

    @staticmethod
    def _calculate_value_features(df: pd.DataFrame, col: str) -> Dict[str, float]:
        features = {}
        values = pd.to_numeric(df[col], errors='coerce').dropna()

        if values.empty:
            return features

        features["value_sum"] = values.sum()
        features["value_mean"] = values.mean()
        features["value_std"] = values.std()
        features["value_skewness"] = values.skew()
        features["value_kurtosis"] = values.kurtosis()
        features["dust_tx_count"] = (values < 1e-5).sum()

        return features

    @staticmethod
    def _calculate_gas_features(df: pd.DataFrame, col: str) -> Dict[str, float]:
        features = {}
        gas_prices = pd.to_numeric(df[col], errors="coerce").dropna()

        if gas_prices.empty:
            return features

        features["gas_price_mean"] = gas_prices.mean()
        features["gas_price_std"] = gas_prices.std()
        spike_threshold = gas_prices.mean() + 2 * gas_prices.std()
        features["gas_spike_events"] = (gas_prices > spike_threshold).sum()

        return features
    

