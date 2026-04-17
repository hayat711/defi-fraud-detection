import duckdb
from data.db_connector import DuckDBConnector
from features.base_features import TransactionalFeatures
import pandas as pd
import json
import numpy as np
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

conn = duckdb.connect('data/defi_features.db')


class NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        elif isinstance(obj, np.floating): return float(obj)
        elif isinstance(obj, np.ndarray): return obj.tolist()
        return super().default(obj)

# === Step 1: Protocol categorizer ===
def categorize_protocol(table_name: str) -> str:
    name = table_name.lower()
    if any(p in name for p in ["uniswap", "sushiswap", "curve", "balancer", "shibaswap"]):
        return "DEX"
    elif any(p in name for p in ["aave", "compound", "cream", "makerdao", "benddao", "arcade"]):
        return "Lending"
    elif any(p in name for p in ["opensea", "blur", "looksrare", "nftfi", "x2y2"]):
        return "NFT"
    return "Unknown"

# === Step 2: Batch protocol-level feature extraction ===
def generate_protocol_features(db_path: str = "defi_protocols.db", output_path: str = "data/features/protocol_features.parquet"):
    with DuckDBConnector(db_path) as db:
        protocols = db.get_all_protocols()
        logger.info(f"Discovered {len(protocols)} protocols")

        results = []

        for proto in protocols:
            table_name = f"proto_{proto}"
            category = categorize_protocol(table_name)
            logger.info(f"\n🔍 Processing {proto} ({category})")

            try:
                df = db.execute_query(f"SELECT * FROM {table_name} LIMIT 10000")  # adjustable
                if df.empty:
                    logger.warning(f"No data found in {proto}")
                    continue

                features = TransactionalFeatures.calculate_all_features(df, address="N/A")
                features["protocol"] = proto
                features["category"] = category
                features["tx_count_raw"] = len(df)
                results.append(features)

            except Exception as e:
                logger.error(f"Failed to extract features for {proto}: {e}")
                continue

        # Save results
        df_features = pd.DataFrame(results)
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        df_features.to_parquet(output_path, index=False)
        
        # Save in duckDB
        conn.execute("CREATE TABLE IF NOT EXISTS protocol_features AS SELECT * FROM df_features")
        # For future updates, you can use con.execute("INSERT INTO ...")
        conn.close()
        
        logger.info(f"\n✅ Saved protocol-level features to {output_path}")

if __name__ == "__main__":
    generate_protocol_features()
