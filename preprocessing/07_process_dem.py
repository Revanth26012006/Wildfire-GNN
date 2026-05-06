import glob
import numpy as np
import pandas as pd
import rasterio

nodes = pd.read_csv("data/processed/nodes.csv")

dem_files = glob.glob("data/raw/dem/tiff/*.tif")

# NOTE:
# We will use nearest tile matching in next version.
# For now, we start with one merged raster later.

print("DEM tiles found:", len(dem_files))
print("✅ Step 2D setup completed (Next: mosaicking + clipping)")
