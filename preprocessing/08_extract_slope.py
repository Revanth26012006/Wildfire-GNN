import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rasterio
import pandas as pd
import numpy as np

nodes = pd.read_csv("data/processed/nodes.csv")
dem_path = "data/raw/dem/india_dem.tif"

print("Opening DEM...")

with rasterio.open(dem_path) as src:
    slopes = []

    for _, node in nodes.iterrows():
        lon, lat = node.lon, node.lat
        row, col = src.index(lon, lat)

        if row <= 0 or col <= 0 or row >= src.height-1 or col >= src.width-1:
            slopes.append(np.nan)
            continue

        # Read 3x3 neighborhood
        window = ((row-1, row+2), (col-1, col+2))
        patch = src.read(1, window=window)

        if np.any(np.isnan(patch)):
            slopes.append(np.nan)
            continue

        dzdx = (patch[1,2] - patch[1,0]) / 2.0
        dzdy = (patch[2,1] - patch[0,1]) / 2.0

        slope = np.sqrt(dzdx**2 + dzdy**2)
        slopes.append(float(slope))

nodes["slope"] = slopes
nodes[["node_id", "slope"]].to_csv("data/processed/node_slope.csv", index=False)

print("✅ node_slope.csv saved")
