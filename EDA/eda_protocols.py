import pandas as pd 
import seaborn as sns 
import matplotlib.pyplot as plt 
from pathlib import Path
Path("eda/plots/protocols").mkdir(parents=True, exist_ok=True)



df = pd.read_parquet("data/features/protocol_features.parquet")

print("✅ Protocol-Level Feature Overview")
print(df.groupby("protocol").mean(numeric_only=True).T)

# Heatmap of protocol-level behavior
pivot = df.pivot_table(index="protocol", values="tx_count", aggfunc="mean")
sns.heatmap(pivot, cmap="Blues", annot=True)
plt.title("Average tx_count per Protocol")
plt.savefig("eda/plots/protocols/protocol_tx_count.png")
