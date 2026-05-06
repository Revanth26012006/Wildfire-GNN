import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pandas as pd
import numpy as np
import glob

nodes = pd.read_csv("data/processed/nodes.csv")

# ---------------------------
# Auto-detect FIRMS CSV file
# ---------------------------
firms_files = glob.glob("data/raw/firms/*.csv")

if len(firms_files) == 0:
    raise FileNotFoundError("❌ No FIRMS CSV found inside data/raw/firms/")

firms_path = firms_files[0]
print("✅ Using FIRMS file:", firms_path)

fires = pd.read_csv(firms_path)

# ---------------------------
# Ensure date column exists
# ---------------------------
if "acq_date" not in fires.columns:
    raise ValueError("❌ FIRMS file does not contain 'acq_date' column.")

fires["acq_date"] = pd.to_datetime(fires["acq_date"], errors="coerce")
fires = fires.dropna(subset=["acq_date"])

# ---------------------------
# Filter year = 2022
# ---------------------------
fires_2022 = fires[fires["acq_date"].dt.year == 2022].copy()
print("Total fire records in 2022:", len(fires_2022))

# ---------------------------
# Create labels for ALL days of year
# ---------------------------
all_dates = pd.date_range("2022-01-01", "2022-12-31", freq="D")

labels = []

for d in all_dates:
    daily = fires_2022[fires_2022["acq_date"].dt.date == d.date()]

    fire_nodes = set()

    for _, f in daily.iterrows():
        dist = np.sqrt((nodes.lat - f.latitude)**2 + (nodes.lon - f.longitude)**2)
        idx = dist.idxmin()
        fire_nodes.add(int(nodes.loc[idx, "node_id"]))

    for nid in nodes["node_id"]:
        labels.append([int(nid), str(d.date()), 1 if nid in fire_nodes else 0])

df = pd.DataFrame(labels, columns=["node_id", "date", "fire"])

# ---------------------------
# Create ignition feature
# ignition(t) = fire(t-1)
# ---------------------------
df["date"] = pd.to_datetime(df["date"])
df = df.sort_values(["node_id", "date"])

df["ignition"] = df.groupby("node_id")["fire"].shift(1).fillna(0).astype(int)

# Convert date back to string
df["date"] = df["date"].dt.strftime("%Y-%m-%d")

df.to_csv("data/processed/fire_labels.csv", index=False)

print("✅ Step 2E completed: fire_labels.csv saved with ignition feature")
