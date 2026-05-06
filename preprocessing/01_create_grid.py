import numpy as np
import pandas as pd
import os

# ======================
# India bounding box
# ======================
LAT_MIN, LAT_MAX = 7.5, 35.0
LON_MIN, LON_MAX = 68.0, 97.0
STEP = 0.1   # grid resolution

os.makedirs("data/processed", exist_ok=True)

nodes = []
node_id = 0

lat_values = np.arange(LAT_MIN, LAT_MAX, STEP)
lon_values = np.arange(LON_MIN, LON_MAX, STEP)

for lat in lat_values:
    for lon in lon_values:
        nodes.append([
            node_id,
            round(lat + STEP / 2, 4),
            round(lon + STEP / 2, 4)
        ])
        node_id += 1

nodes_df = pd.DataFrame(
    nodes,
    columns=["node_id", "lat", "lon"]
)

nodes_df.to_csv("data/processed/nodes.csv", index=False)

print("✅ Step 1A completed")
print("Total nodes:", len(nodes_df))
