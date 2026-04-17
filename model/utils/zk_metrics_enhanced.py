import pandas as pd
import matplotlib.pyplot as plt 
import seaborn as sns 
import numpy as np
import os 

# Set seaborn theme
sns.set_theme(style='whitegrid')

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

# 5. Model Size vs. Proof Size (IMPROVED with Log Scale)
plt.figure(figsize=(10, 8))

# Create subplot with log scale
ax5 = plt.gca()

# Scatter plot with different colors and markers for each model
colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']  # Blue, Orange, Green, Red
markers = ['o', 's', '^', 'D']  # Circle, Square, Triangle, Diamond
sizes = [120, 120, 120, 120]  # Consistent size for all points

for i, model in enumerate(df['Model']):
    plt.scatter(df.loc[i, 'Model Size'], df.loc[i, 'Proof Size'], 
               color=colors[i], marker=markers[i], s=sizes[i], 
               label=model, alpha=0.8, edgecolors='black', linewidth=1)

# Set log scale for both axes
plt.xscale('log')
plt.yscale('log')

# Add grid for better readability with log scale
plt.grid(True, which="both", alpha=0.3, linestyle='-', linewidth=0.5)
plt.grid(True, which="minor", alpha=0.2, linestyle='--', linewidth=0.3)

# Customize labels and title
plt.xlabel("Model Size (KB) - Log Scale", fontsize=12, fontweight='bold')
plt.ylabel("Proof Size (KB) - Log Scale", fontsize=12, fontweight='bold')
plt.title("Model Size vs Proof Size Comparison\n(Log-Log Scale for Better Visualization)", 
          fontsize=14, fontweight='bold', pad=20)

# Add annotations with model names and values
for i, model in enumerate(df['Model']):
    x_pos = df.loc[i, 'Model Size']
    y_pos = df.loc[i, 'Proof Size']
    
    # Offset annotations to avoid overlap
    if model == 'SVM':  # SVM is the outlier, position it differently
        plt.annotate(f'{model}\n({x_pos}KB, {y_pos}KB)', 
                    (x_pos, y_pos), 
                    xytext=(x_pos*0.3, y_pos*0.6), 
                    fontsize=10, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor=colors[i], alpha=0.3),
                    arrowprops=dict(arrowstyle='->', connectionstyle='arc3,rad=0.1', 
                                  color='black', alpha=0.7))
    else:
        plt.annotate(f'{model}\n({x_pos}KB, {y_pos}KB)', 
                    (x_pos, y_pos), 
                    xytext=(10, 10), textcoords='offset points',
                    fontsize=10, fontweight='bold',
                    bbox=dict(boxstyle="round,pad=0.3", facecolor=colors[i], alpha=0.3),
                    arrowprops=dict(arrowstyle='->', color='black', alpha=0.7))

# Customize legend
plt.legend(title='Models', title_fontsize=12, fontsize=11, 
          loc='upper left', frameon=True, fancybox=True, shadow=True)

# Set axis limits for better visualization
plt.xlim(50, 5000)
plt.ylim(50, 1000)

# Add interpretation text
plt.figtext(0.5, 0.02, 
           "Note: Log scale reveals that SVM has disproportionately large model and proof sizes\n" +
           "compared to tree-based models (LGBM, XGB) and neural networks (DNN)",
           ha='center', fontsize=10, style='italic', color='gray')

plt.tight_layout()
plt.subplots_adjust(bottom=0.15)  # Make room for the note
plt.savefig("plots/zkml_metrics/model_vs_proof_size_log.png", dpi=300, bbox_inches='tight')
plt.show()

# 6. Additional: Linear Scale Version for Comparison
plt.figure(figsize=(10, 8))

# Create the same plot but with linear scale
for i, model in enumerate(df['Model']):
    plt.scatter(df.loc[i, 'Model Size'], df.loc[i, 'Proof Size'], 
               color=colors[i], marker=markers[i], s=sizes[i], 
               label=model, alpha=0.8, edgecolors='black', linewidth=1)

# Linear scale
plt.grid(True, alpha=0.3)
plt.xlabel("Model Size (KB)", fontsize=12, fontweight='bold')
plt.ylabel("Proof Size (KB)", fontsize=12, fontweight='bold')
plt.title("Model Size vs Proof Size Comparison\n(Linear Scale)", 
          fontsize=14, fontweight='bold', pad=20)

# Add annotations
for i, model in enumerate(df['Model']):
    x_pos = df.loc[i, 'Model Size']
    y_pos = df.loc[i, 'Proof Size']
    
    plt.annotate(f'{model}\n({x_pos}KB, {y_pos}KB)', 
                (x_pos, y_pos), 
                xytext=(10, 10), textcoords='offset points',
                fontsize=10, fontweight='bold',
                bbox=dict(boxstyle="round,pad=0.3", facecolor=colors[i], alpha=0.3),
                arrowprops=dict(arrowstyle='->', color='black', alpha=0.7))

plt.legend(title='Models', title_fontsize=12, fontsize=11, 
          loc='upper left', frameon=True, fancybox=True, shadow=True)

plt.figtext(0.5, 0.02, 
           "Note: Linear scale shows the extreme difference in SVM's size metrics",
           ha='center', fontsize=10, style='italic', color='gray')

plt.tight_layout()
plt.subplots_adjust(bottom=0.12)
plt.savefig("plots/zkml_metrics/model_vs_proof_size_linear.png", dpi=300, bbox_inches='tight')
plt.show()

# 7. Summary Statistics Table
print("\n" + "="*60)
print("ZKML BENCHMARK SUMMARY STATISTICS")
print("="*60)

summary_stats = df[['Model', 'Model Size', 'Proof Size', 'Proof Time (s)', 'PK Size']].copy()
summary_stats['Size Ratio (Model/Proof)'] = summary_stats['Model Size'] / summary_stats['Proof Size']
summary_stats['Efficiency Score'] = (1 / summary_stats['Proof Time (s)']) * (1 / summary_stats['Model Size']) * 1000

print(summary_stats.round(2).to_string(index=False))
print("\nKey Insights:")
print("- SVM has the largest model size (3174 KB) and proof size (776 KB)")
print("- Tree-based models (LGBM, XGB) have the smallest and most consistent sizes")
print("- DNN offers a good balance between size and performance")
print("- Log scale visualization reveals the proportional relationships better")