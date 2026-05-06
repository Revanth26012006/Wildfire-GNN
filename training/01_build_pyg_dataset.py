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

print("Edges columns:", edges.columns.tolist())

# Auto detect edge columns
edge_cols = edges.columns.tolist()

if len(edge_cols) < 2:
    raise ValueError("❌ edges.csv must have at least 2 columns for edges.")

src_col = edge_cols[0]
dst_col = edge_cols[1]

print(f"✅ Using edge columns: {src_col}, {dst_col}")

# -----------------------------
# Load node features per date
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

df[feature_cols] = df[feature_cols].fillna(0)

# -----------------------------
# Convert edges to edge_index
# -----------------------------
edge_index = torch.tensor(edges[[src_col, dst_col]].values.T, dtype=torch.long)

# -----------------------------
# Build per-day graphs
# -----------------------------
dates = sorted(df["date"].unique())
print("Total days:", len(dates))

for d in dates:
    daily = df[df["date"] == d].sort_values("node_id")

    x = torch.tensor(daily[feature_cols].values, dtype=torch.float)
    y = torch.tensor(daily["fire"].values, dtype=torch.long)

    data = Data(x=x, edge_index=edge_index, y=y)

    torch.save(data, f"data/final/graph_{d}.pt")
    print("✅ Saved:", d)

print("🎉 Step 3 completed: PyG daily graph dataset ready")
