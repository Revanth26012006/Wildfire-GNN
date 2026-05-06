import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import rasterio
import pandas as pd
import numpy as np

nodes = pd.read_csv("data/processed/nodes.csv")

dem_path = "data/raw/dem/india_dem.tif"

print("Opening DEM...")
with rasterio.open(dem_path) as src:

    elevations = []

    for _, node in nodes.iterrows():
        lon = node.lon
        lat = node.lat

        # Convert lat/lon → raster row/col
        row, col = src.index(lon, lat)

        # Handle out-of-bounds safely
        if row < 0 or col < 0 or row >= src.height or col >= src.width:
            elevations.append(np.nan)
            continue

        val = src.read(1, window=((row, row+1), (col, col+1)))[0][0]

        # Replace nodata with NaN
        if src.nodata is not None and val == src.nodata:
            val = np.nan

        elevations.append(val)

nodes["elevation"] = elevations

out = nodes[["node_id", "elevation"]]
out.to_csv("data/processed/node_dem.csv", index=False)

print("✅ Step 2D-4 completed: node_dem.csv saved")
