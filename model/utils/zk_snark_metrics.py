import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns 
import os 

# Set seaborn theme
sns.set_theme(style='whitegrid')

# Data
data = {
    "Model": ["LGBM", "XGB", "SVM", "DNN"],
    "Setup Time (s)": [7.541, 7.236, 120.01, 6.562],
    "PK Time (s)": [3.628, 3.527, 28.196, 2.681],
    "VK Time (s)": [1.594, 1.675, 22.386, 2.481],
    "Gen-Witness Time (s)": [0.070, 0.068, 1.101, 0.210],
    "Proof Time (s)": [10.561, 10.783, 137.328, 8.65],
    "Verify Time (s)": [0.3, 0.3, 0.13, 0.3],
    "Model Size": [224, 224, 5984, 1144],
    "PK Size": [3087776, 3089096, 21379656, 2065544],
    "Proof Size": [64, 64, 776, 72]
}

# df = pd.DataFrame(data)


# Updated human-friendly zkML benchmark data
df = pd.DataFrame({
    "Model": ["LGBM", "XGB", "SVM", "DNN"],
    "Setup Time (s)": [7.54, 7.24, 120.01, 6.56],
    "PK Time (s)": [3.63, 3.53, 28.20, 2.68],
    "VK Time (s)": [1.59, 1.68, 22.39, 2.48],
    "Gen-Witness Time (s)": [0.07, 0.07, 1.10, 0.21],
    "Proof Time (s)": [10.56, 10.78, 137.33, 8.65],
    "Verify Time (s)": [0.30, 0.30, 0.13, 0.30],
    "Model Size": [114, 113, 3174, 583],
    "PK Size": [1.57, 1.57, 10.93, 1.06],
    "VK Size (MB)": [1.56, 1.64, 22.19, 2.42],
    "Proof Size": [64, 64, 776, 72],
    "Gas Fee (Verify)": [1_518_120, 1_530_000, 2_200_000, 1_411_144]
})


# Helper function to annotate bars
def annotate_bars(ax, fmt="%.1f"):
    for p in ax.patches:
        ax.annotate(fmt % p.get_height(), (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=8, color='black')

# Helper function to save plots
def save_plot(fig, name: str, tight=True, dpi=300):
    out_dir = "plots/zkml_metrics"
    os.makedirs(out_dir, exist_ok=True)
    if tight:
        fig.tight_layout()
    fig.savefig(os.path.join(out_dir, f"{name}.png"), dpi=dpi)
    plt.close(fig)  # Close the figure after saving to free memory

# 1. Proof Time
plt.figure(figsize=(8, 5))
ax1 = sns.barplot(x="Model", y="Proof Time (s)", data=df, palette="Set2")
annotate_bars(ax1)
plt.title("Proof Time by Model")
plt.ylabel("Time (s)")
plt.tight_layout()
plt.savefig("plots/zkml_metrics/proof_time.png", dpi=300)
plt.show()

# 2. Proving Key Size
plt.figure(figsize=(8, 5))
ax2 = sns.barplot(x="Model", y="PK Size", data=df, palette="coolwarm")
annotate_bars(ax2, fmt="%.0f")
plt.title("Proving Key Size by Model")
plt.ylabel("Size (GB)")
plt.tight_layout()
plt.savefig("plots/zkml_metrics/pk_size.png", dpi=300)
plt.show()

# 3. Proof Size
plt.figure(figsize=(8, 5))
ax3 = sns.barplot(x="Model", y="Proof Size", data=df, palette="viridis")
annotate_bars(ax3)
plt.title("Proof Size by Model")
plt.ylabel("Size (KB)")
plt.tight_layout()
plt.savefig("plots/zkml_metrics/proof_size.png", dpi=300)
plt.show()

# 4. Stacked zkML Time Components
time_components = df[["Model", "PK Time (s)", "VK Time (s)", "Proof Time (s)", "Verify Time (s)"]]
time_components.set_index("Model", inplace=True)
time_components.plot(kind='bar', stacked=True, colormap="Paired", figsize=(10, 6))
plt.title("Stacked zkML Time Components by Model")
plt.ylabel("Time (s)")
plt.xticks(rotation=0)
plt.legend(title="Component", bbox_to_anchor=(1.05, 1), loc='upper left')
plt.tight_layout()
plt.savefig("plots/zkml_metrics/stacked_time.png", dpi=300)
plt.show()

# 5. Model Size vs. Proof Size
plt.figure(figsize=(8, 6))
ax5 = sns.scatterplot(data=df, x="Model Size", y="Proof Size", hue="Model", s=100, palette="deep")
for i in range(df.shape[0]):
    plt.text(df["Model Size"][i]+10, df["Proof Size"][i]+5, df["Model"][i], fontsize=9)
plt.title("Model Size vs Proof Size")
plt.xlabel("Model Size (ONNX size in KB)")
plt.ylabel("Proof Size (KB)")
plt.tight_layout()
plt.savefig("plots/zkml_metrics/model_vs_proof_size.png", dpi=300)
plt.show()