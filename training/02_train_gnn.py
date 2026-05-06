import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
import torch
import numpy as np
from torch_geometric.data import Data
from models.gnn_model import WildfireGCN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

files = sorted(glob.glob("data/final/graph_*.pt"))

split = int(len(files) * 0.8)
train_files = files[:split]
test_files = files[split:]

print("Train days:", len(train_files))
print("Test days:", len(test_files))

sample: Data = torch.load(train_files[0], weights_only=False)
in_channels = sample.x.shape[1]

model = WildfireGCN(in_channels).to(device)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

# -----------------------------
# Compute pos_weight
# -----------------------------
print("Computing pos_weight...")

fire_count = 0
nofire_count = 0

for f in train_files[:30]:
    data: Data = torch.load(f, weights_only=False)
    y = data.y.numpy()
    fire_count += (y == 1).sum()
    nofire_count += (y == 0).sum()

fire_count = max(fire_count, 1)

pos_weight = torch.tensor([nofire_count / fire_count], dtype=torch.float).to(device)
print("pos_weight:", pos_weight.item())

loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)

EPOCHS = 10

for epoch in range(EPOCHS):
    model.train()
    total_loss = 0
    steps = 0

    for f in train_files:
        data: Data = torch.load(f, weights_only=False)
        data = data.to(device)

        optimizer.zero_grad()

        logits = model(data.x, data.edge_index)     # shape [N]
        y = data.y.float()                          # BCE needs float

        loss = loss_fn(logits, y)

        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        total_loss += loss.item()
        steps += 1

    print(f"Epoch {epoch+1}/{EPOCHS} Avg Loss: {total_loss/max(steps,1):.6f}")

os.makedirs("checkpoints", exist_ok=True)
torch.save(model.state_dict(), "checkpoints/wildfire_gnn.pt")

print("✅ Training completed and model saved")
