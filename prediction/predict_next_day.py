import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import pandas as pd
import numpy as np
from torch_geometric.data import Data
from models.gnn_model import WildfireGCN

# -----------------------------
# Load latest graph
# -----------------------------
files = sorted([f for f in os.listdir("data/final") if f.startswith("graph_")])
latest_file = files[-1]

print("Using date:", latest_file.replace("graph_", "").replace(".pt", ""))

data = torch.load(f"data/final/{latest_file}", weights_only=False)

# -----------------------------
# Load node mapping (lat/lon)
# -----------------------------
node_map = pd.read_csv("data/final/node_mapping.csv")

# -----------------------------
# Load trained model
# -----------------------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

in_channels = data.x.shape[1]
model = WildfireGCN(in_channels).to(device)
model.load_state_dict(torch.load("checkpoints/wildfire_gnn.pt", map_location=device))
model.eval()

data = data.to(device)

# -----------------------------
# Predict
# -----------------------------
with torch.no_grad():
    logits = model(data.x, data.edge_index)
    probs = torch.sigmoid(logits).cpu().numpy()

print("Min prob:", probs.min())
print("Max prob:", probs.max())
print("Mean prob:", probs.mean())

# -----------------------------
# Adaptive Threshold (Top 10%)
# -----------------------------
threshold = np.percentile(probs, 90)
print("Auto threshold (90th percentile):", threshold)

pred = (probs >= threshold).astype(int)

# -----------------------------
# Risk Level Categorization
# -----------------------------
p95 = np.percentile(probs, 95)
p90 = np.percentile(probs, 90)
p75 = np.percentile(probs, 75)

def risk_level(p):
    if p >= p95:
        return "Extreme"
    elif p >= p90:
        return "High"
    elif p >= p75:
        return "Moderate"
    else:
        return "Low"

risk_labels = [risk_level(p) for p in probs]

# -----------------------------
# Save predictions
# -----------------------------
output = node_map.copy()
output["fire_probability"] = probs
output["predicted_fire"] = pred
output["risk_level"] = risk_labels

out_path = "data/final/predictions_next_day.csv"
output.to_csv(out_path, index=False)

print("✅ Predictions saved:", out_path)
print("Total predicted fire nodes:", pred.sum())
