import pandas as pd
import os

STEP = 0.1

nodes = pd.read_csv("data/processed/nodes.csv")

# Map coordinates → node_id
coord_to_id = {
    (round(row.lat, 4), round(row.lon, 4)): row.node_id
    for _, row in nodes.iterrows()
}

edges = []

for _, row in nodes.iterrows():
    lat = round(row.lat, 4)
    lon = round(row.lon, 4)
    src = row.node_id

    neighbors = [
        (round(lat + STEP, 4), lon),
        (round(lat - STEP, 4), lon),
        (lat, round(lon + STEP, 4)),
        (lat, round(lon - STEP, 4)),
    ]

    for nb in neighbors:
        if nb in coord_to_id:
            edges.append([src, coord_to_id[nb]])

edges_df = pd.DataFrame(edges, columns=["source", "target"])

edges_df.to_csv("data/processed/edges.csv", index=False)

print("✅ Step 1B completed")
print("Total edges:", len(edges_df))
