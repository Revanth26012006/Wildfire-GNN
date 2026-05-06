import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
import torch
import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
from torch_geometric.data import Data
from models.gnn_model import WildfireGCN
import torch.nn.functional as F

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

files = sorted(glob.glob("data/final/graph_*.pt"))
split = int(len(files) * 0.8)
test_files = files[split:]

sample = torch.load(files[0], weights_only=False)
in_channels = sample.x.shape[1]

model = WildfireGCN(in_channels).to(device)
model.load_state_dict(torch.load("checkpoints/wildfire_gnn.pt", map_location=device))
model.eval()

all_probs = []
all_true = []

with torch.no_grad():
    for f in test_files:
        data: Data = torch.load(f, weights_only=False).to(device)
        logits = model(data.x, data.edge_index)

        probs = F.softmax(logits, dim=1)[:, 1]  # fire prob
        all_probs.append(probs.cpu().numpy())
        all_true.append(data.y.cpu().numpy())

all_probs = np.concatenate(all_probs)
all_true = np.concatenate(all_true)

print("Total test samples:", len(all_true))

thresholds = np.arange(0.1, 0.95, 0.05)

best_f1 = 0
best_t = 0

for t in thresholds:
    pred = (all_probs >= t).astype(int)

    p = precision_score(all_true, pred, zero_division=0)
    r = recall_score(all_true, pred, zero_division=0)
    f1 = f1_score(all_true, pred, zero_division=0)

    print(f"Threshold={t:.2f}  Precision={p:.4f}  Recall={r:.4f}  F1={f1:.4f}")

    if f1 > best_f1:
        best_f1 = f1
        best_t = t

print("\n✅ Best Threshold:", best_t)
print("✅ Best F1:", best_f1)
