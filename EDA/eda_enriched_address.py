import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import numpy as np

from pathlib import Path
Path("eda/plots/enriched").mkdir(parents=True, exist_ok=True)

df = pd.read_parquet("data/features/enriched_address_features.parquet")

print("\n✅ Enriched Dataset Shape:", df.shape)
print(df.describe().T)

# Correlation heatmap
corr = df.select_dtypes(include="number").corr()
corr_cleaned = corr.replace([np.inf, -np.inf], np.nan).dropna(axis=0, how='any').dropna(axis=1, how='any')

sns.set(font_scale=0.8)
sns.clustermap(corr_cleaned, cmap="coolwarm", figsize=(14, 12), center=0)
plt.savefig("eda/plots/enriched/correlation_matrix.png")
plt.clf()

# Feature importance candidates vs. fraud flags
if "protocol_hop_count" in df.columns:
    sns.histplot(df["protocol_hop_count"], bins=20)
    plt.title("Protocol Hop Count Distribution")
    plt.savefig("eda/plots/enriched/protocol_hop_count.png")
    plt.clf()

if "category_diversity" in df.columns:
    sns.histplot(df["category_diversity"], bins=10)
    plt.title("Category Diversity")
    plt.savefig("eda/plots/enriched/category_diversity.png")
    plt.clf()

