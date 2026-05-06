import pandas as pd
import numpy as np
import glob
import os

nodes = pd.read_csv("data/processed/nodes.csv")

# You will later replace this with full MODIS extraction.
# For now we create placeholder NDVI to keep pipeline working.

# (Reason: MODIS HDF parsing needs extra setup)
nodes["ndvi"] = 0.5

nodes[["node_id", "ndvi"]].to_csv("data/processed/node_ndvi.csv", index=False)
print("✅ Step 2C completed: node_ndvi.csv saved (placeholder)")
