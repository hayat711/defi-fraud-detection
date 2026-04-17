import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from pathlib import Path

df = pd.read_parquet("data/features/address_level.parquet")
print("📊 Shape:", df.shape)
print("🧠 Columns:", df.columns.tolist())
print(df.head(3))

# Drop string columns for numeric EDA
numeric_df = df.select_dtypes(include="number")

# Basic stats
print("\n📈 Address-Level Features Summary:")
print(numeric_df.describe().T)

# Distribution plots for key transactional features
features_to_plot = [
    "tx_count", "value_mean", "value_std", "gas_price_mean", "gas_spike_events", "flashloan_usage_count",
    "borrow_repay_ratio", "stablecoin_ratio", "burstiness_score", "session_count"
]

Path("eda/plots/address_level").mkdir(parents=True, exist_ok=True)

for feat in features_to_plot:
    if feat in df.columns:
        sns.histplot(df[feat], kde=True)
        plt.title(f"{feat} Distribution")
        plt.tight_layout()
        plt.savefig(f"eda/plots/address_level/{feat}.png")
        plt.clf()
