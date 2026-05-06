import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
import torch
import numpy as np
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score
from models.gnn_model import WildfireGCN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

files = sorted(glob.glob("data/final/graph_*.pt"))

split = int(len(files) * 0.8)
test_files = files[split:]

print("Test days:", len(test_files))

sample = torch.load(test_files[0], weights_only=False)
in_channels = sample.x.shape[1]

model = WildfireGCN(in_channels).to(device)
model.load_state_dict(torch.load("checkpoints/wildfire_gnn.pt", map_location=device))
model.eval()

all_preds = []
all_labels = []
all_probs = []

with torch.no_grad():
    for f in test_files:
        data = torch.load(f, weights_only=False).to(device)

        logits = model(data.x, data.edge_index)
        probs = torch.sigmoid(logits).cpu().numpy()

        all_probs.extend(probs)
        all_labels.extend(data.y.cpu().numpy())

# Adaptive threshold
threshold = np.percentile(all_probs, 90)
preds = (np.array(all_probs) >= threshold).astype(int)

print("Threshold used:", threshold)

print("\nConfusion Matrix:\n", confusion_matrix(all_labels, preds))

print("\nClassification Report:\n")
print(classification_report(all_labels, preds, digits=4))

print("ROC-AUC:", roc_auc_score(all_labels, all_probs))
