import os
import torch
import pandas as pd
import numpy as np
from torch_geometric.data import Data

os.makedirs("data/final", exist_ok=True)

# -----------------------------
# Load graph structure
# -----------------------------
nodes = pd.read_csv("data/processed/nodes.csv")
edges = pd.read_csv("data/processed/edges.csv")

# -----------------------------
# Load merged dataset
# -----------------------------
df = pd.read_csv("data/processed/node_features.csv")

feature_cols = [
    "temperature",
    "wind_u",
    "wind_v",
    "precipitation",
    "ndvi",
    "elevation",
    "slope",
    "ignition"
]


# -----------------------------
# Ensure numeric
# -----------------------------
for col in feature_cols + ["fire"]:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# -----------------------------
# Replace inf with NaN
# -----------------------------
df = df.replace([np.inf, -np.inf], np.nan)

# -----------------------------
# Drop rows with NaN in features
# -----------------------------
df = df.dropna(subset=feature_cols + ["fire"])

# -----------------------------
# VALID NODE FILTER (land + valid data)
# -----------------------------
df["valid_node"] = (
    (df["elevation"] > 0) &
    (df["slope"] >= 0) &
    (df["ndvi"] > 0) &
    (df["temperature"] > -50) &   # sanity
    (df["temperature"] < 60) &    # sanity
    (df["precipitation"] >= 0)
)

print("Total rows:", len(df))
print("Valid rows:", df["valid_node"].sum())

df = df[df["valid_node"] == True].copy()

# -----------------------------
# Clip extreme values (IMPORTANT)
# -----------------------------
df["wind_u"] = df["wind_u"].clip(-50, 50)
df["wind_v"] = df["wind_v"].clip(-50, 50)
df["temperature"] = df["temperature"].clip(-50, 60)
df["precipitation"] = df["precipitation"].clip(0, 0.2)  # ERA5 tp is in meters
df["ndvi"] = df["ndvi"].clip(0, 1)
df["slope"] = df["slope"].clip(0, 90)

# -----------------------------
# Normalize features (helps training stability)
# -----------------------------
# Simple min-max / scaling (per feature)
df["temperature"] = (df["temperature"] + 50) / 110
df["wind_u"] = (df["wind_u"] + 50) / 100
df["wind_v"] = (df["wind_v"] + 50) / 100
df["precipitation"] = df["precipitation"] / 0.2
df["elevation"] = df["elevation"] / df["elevation"].max()
df["slope"] = df["slope"] / 90.0

# -----------------------------
# Reindex nodes for PyG
# -----------------------------
valid_nodes = sorted(df["node_id"].unique())
node_map = {nid: i for i, nid in enumerate(valid_nodes)}

df["new_node_id"] = df["node_id"].map(node_map)

# Filter edges
src = edges.columns[0]
dst = edges.columns[1]

edges = edges[edges[src].isin(valid_nodes) & edges[dst].isin(valid_nodes)].copy()
edges[src] = edges[src].map(node_map)
edges[dst] = edges[dst].map(node_map)

edge_index = torch.tensor(edges[[src, dst]].values.T, dtype=torch.long)

# -----------------------------
# Save mapping for prediction/plotting
# -----------------------------
mapping_df = nodes[nodes["node_id"].isin(valid_nodes)].copy()
mapping_df["new_node_id"] = mapping_df["node_id"].map(node_map)
mapping_df.to_csv("data/final/node_mapping.csv", index=False)

print("✅ node_mapping.csv saved")

# -----------------------------
# Build per-day graphs
# -----------------------------
dates = sorted(df["date"].unique())
print("Total days:", len(dates))

for d in dates:
    daily = df[df["date"] == d].sort_values("new_node_id")

    x_np = daily[feature_cols].values.astype(np.float32)
    y_np = daily["fire"].values.astype(np.int64)

    # Safety check
    if np.isnan(x_np).any() or np.isinf(x_np).any():
        print("❌ NaN/Inf found in date:", d)
        continue

    x = torch.tensor(x_np, dtype=torch.float)
    y = torch.tensor(y_np, dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, y=y)
    torch.save(data, f"data/final/graph_{d}.pt")

print("🎉 Step 3 fixed: graphs saved cleanly")
