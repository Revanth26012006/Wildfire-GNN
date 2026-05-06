import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
from torch_geometric.data import Data
from models.gnn_model import WildfireGCN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

files = sorted(glob.glob("data/final/graph_*.pt"))
split = int(len(files) * 0.8)
test_files = files[split:]

sample = torch.load(files[0], weights_only=False)
in_channels = sample.x.shape[1]

model = WildfireGCN(in_channels).to(device)
model.load_state_dict(torch.load("checkpoints/wildfire_gnn.pt", map_location=device))
model.eval()

y_true, y_pred = [], []

with torch.no_grad():
    for f in test_files:
        data: Data = torch.load(f, weights_only=False).to(device)
        out = model(data.x, data.edge_index)
        pred = out.argmax(dim=1)

        y_true.extend(data.y.cpu().numpy())
        y_pred.extend(pred.cpu().numpy())

cm = confusion_matrix(y_true, y_pred)
report = classification_report(y_true, y_pred)

os.makedirs("results", exist_ok=True)

np.savetxt("results/confusion_matrix.txt", cm, fmt="%d")
with open("results/classification_report.txt", "w") as f:
    f.write(report)

print("✅ Saved:")
print("results/confusion_matrix.txt")
print("results/classification_report.txt")
