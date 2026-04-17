import pandas as pd
from typing import Dict

class TokenFeatures:
    @staticmethod
    def calculate_token_diversity(df: pd.DataFrame) -> Dict[str, int]:
        """Counts number of unique tokens used by the address."""
        token_cols = ["token", "token_address", "contract_address", "crTokenAddress"]

        found_cols = [col for col in token_cols if col in df.columns]
        tokens = set()

        for col in found_cols:
            tokens.update(df[col].dropna().astype(str).str.lower().unique())

        return {
            "token_diversity": len(tokens)
        }
