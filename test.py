import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt


# df = pd.read_parquet("data/features/protocol_features.parquet")
# print(df.head())
# print(df.shape)
# print(df.describe())


# df_features = pd.read_parquet("data/features/address_level.parquet")
# print(df_features.head())
# print(df_features.shape)
# print(df_features.describe())



# df_features = pd.read_parquet("data/features/enriched_address_features.parquet")
# print(df_features.head())
# print(df_features.shape)
# print(df_features.describe())

df = pd.read_parquet("data/final/fused_with_category.parquet")
print(df.columns)
print(df.head(3))
print(df.shape)
print(df.describe())