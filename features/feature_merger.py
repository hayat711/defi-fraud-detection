from features.base_features import TransactionalFeatures
from features.dex_features import DEXFeatures
from features.lending_features import LendingFeatures
from features.nft_features import NFTFeatures
from features.general_features import GeneralFeatures
from features.termporal_activity_features import TemporalActivityFeatures
from features.defi_event_features import DeFiEventFeatures
from features.protocol_level_features import ProtocolLevelFeatures
from features.token_features import TokenFeatures


def extract_all_features(df, address, category):
    base_feats = TransactionalFeatures.calculate_all_features(df, address)

    if category == "DEX":
        cat_feats = DEXFeatures.calculate_dex_features(df)
    elif category == "Lending":
        cat_feats = LendingFeatures.calculate_lending_features(df)
    elif category == "NFT":
        cat_feats = NFTFeatures.calculate_nft_features(df)
    else:
        cat_feats = {}

    # General features (apply to all)
    gen_feats = GeneralFeatures.calculate_general_features(df)

    # Add temporal features 
    if "datetime" in df.columns and df["datetime"].notna().sum() > 1:
        temporal_feats = TemporalActivityFeatures.calculate_temporal_features(df)
    else:
        temporal_feats = {}

    # Add DeFi event features 
    event_feats = DeFiEventFeatures.calculate_event_features(df)

    # Add Protocol count and category diversity 
    proto_diversity_feats = ProtocolLevelFeatures.calculate_protocol_stats(
        protocols_seen=[df.get("protocol", "unknown")],
        categories_seen=[category]
    )

    # Fee efficiency 
    efficeiency_feats = ProtocolLevelFeatures.calculate_fee_efficiency(df)

    # Token features 
    token_feats = TokenFeatures.calculate_token_diversity(df)


    return {
        **base_feats, 
        **cat_feats, 
        **gen_feats, 
        **temporal_feats,
        **event_feats,
        **proto_diversity_feats,
        **efficeiency_feats,
        **token_feats,
        "address": address, 
        "category": category
        }
