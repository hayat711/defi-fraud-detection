from data.db_connector import DuckDBConnector
from features.feature_merger import extract_all_features
from utils.address_helper import detect_user_address_column

from pathlib import Path
import pandas as pd
from tqdm import tqdm

def categorize_protocol(proto):
    proto = proto.lower()
    if any(p in proto for p in ["uniswap", "curve", "sushiswap", "balancer", "shibaswap"]): return "DEX"
    if any(p in proto for p in ["aave", "compound", "makerdao", "cream", "benddao", "arcade"]): return "Lending"
    if any(p in proto for p in ["blur", "opensea", "looksrare", "nftfi", "x2y2"]): return "NFT"
    return "Unknown"

def extract_all_address_features(db_path, output_parquet, output_duckdb, limit=5000):
    all_features = []
    with DuckDBConnector(db_path) as db:
        for proto in db.get_all_protocols():
            table = f"proto_{proto}"
            category = categorize_protocol(proto)
            df = db.execute_query(f"SELECT * FROM {table} LIMIT {limit}")
            if df.empty: continue

            addr_col = detect_user_address_column(df.columns)
            if not addr_col:
                print(f"⚠️ No user address column found for {proto}")
                continue
            
            df = df[df[addr_col].notna()]
            df[addr_col] = df[addr_col].str.lower()

            for address, group in tqdm(df.groupby(addr_col), desc=f"{proto}"):
                feats = extract_all_features(group, address, category)
                feats["protocol"] = proto
                all_features.append(feats)

    df_final = pd.DataFrame(all_features)

    # Convert large int columns to float64 or normalize
    for col in df_final.columns:
                if "value" in col or "amount" in col:
                        df_final[col] = pd.to_numeric(df_final[col], errors="coerce")
                        if df_final[col].max() > 1e18:
                        # Probably in wei, convert to ETH
                                df_final[col] = df_final[col] / 1e18
                        else:
                                df_final[col] = df_final[col].astype(float)
        
    # Save to Parquet
    Path(output_parquet).parent.mkdir(exist_ok=True, parents=True)
    df_final.to_parquet(output_parquet, index=False)
    
    # Save to DuckDB
    con = DuckDBConnector(output_duckdb).conn
    con.execute("CREATE OR REPLACE TABLE address_features AS SELECT * FROM df_final")
    con.close()

    print(f"✅ Saved {len(df_final)} address-level rows to {output_parquet} & DuckDB.")

if __name__ == "__main__":
    extract_all_address_features(
        db_path="defi_protocols.db",
        output_parquet="data/features/address_level.parquet",
        output_duckdb="data/features/address_level.duckdb"
    )
