import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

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

df = pd.DataFrame(data)

# Plot 1: Proof Time
fig_proof_time = px.bar(df, x="Model", y="Proof Time (s)", title="Proof Time by Model")
fig_proof_time.show()

# Plot 2: PK Size
fig_pk_size = px.bar(df, x="Model", y="PK Size", title="Proving Key Size by Model")
fig_pk_size.show()

# Plot 3: Proof Size
fig_proof_size = px.bar(df, x="Model", y="Proof Size", title="Proof Size by Model")
fig_proof_size.show()

# Plot 4: Stacked Time Components
fig_time_stack = go.Figure()
fig_time_stack.add_trace(go.Bar(name='PK Time (s)', x=df["Model"], y=df["PK Time (s)"]))
fig_time_stack.add_trace(go.Bar(name='VK Time (s)', x=df["Model"], y=df["VK Time (s)"]))
fig_time_stack.add_trace(go.Bar(name='Proof Time (s)', x=df["Model"], y=df["Proof Time (s)"]))
fig_time_stack.add_trace(go.Bar(name='Verify Time (s)', x=df["Model"], y=df["Verify Time (s)"]))
fig_time_stack.update_layout(barmode='stack', title="Stacked zkML Time Components by Model")
fig_time_stack.show()

# Plot 5: Scatter Model Size vs Proof Size
fig_model_vs_proof_size = px.scatter(
    df, x="Model Size", y="Proof Size", text="Model",
    title="Model Size vs Proof Size", size_max=60
)
fig_model_vs_proof_size.show()
