import pandas as pd
from cross_protocol_features import CrossProtocolFeatures

def postprocess_and_save():
    df = pd.read_parquet("data/features/address_level.parquet")

    # Enrich
    df_cross = CrossProtocolFeatures.enrich_cross_protocol_features(df)

    # Merge
    df_enriched = pd.merge(df, df_cross, on="address", how="left")

    # Save
    df_enriched.to_parquet("data/features/enriched_address_features.parquet", index=False)
    print("✅ Enriched features saved.")

if __name__ == "__main__":
    postprocess_and_save()
