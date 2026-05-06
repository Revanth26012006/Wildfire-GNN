import os
import glob
import rasterio
from rasterio.merge import merge
from rasterio.windows import from_bounds

# -----------------------------
# Paths
# -----------------------------
dem_tiles_dir = "data/raw/dem/tiff"
clipped_dir = "data/raw/dem/clipped_tiles"
output_path = "data/raw/dem/india_dem.tif"

os.makedirs(clipped_dir, exist_ok=True)
os.makedirs("data/raw/dem", exist_ok=True)

# -----------------------------
# India Bounding Box
# left, bottom, right, top
# -----------------------------
INDIA_BOUNDS = (68.0, 7.5, 97.0, 35.0)

# -----------------------------
# Step 1: Clip each tile
# -----------------------------
tif_files = glob.glob(os.path.join(dem_tiles_dir, "*.tif"))
print("Total DEM tiles:", len(tif_files))

kept = 0

for f in tif_files:
    out_tile = os.path.join(clipped_dir, os.path.basename(f))

    if os.path.exists(out_tile):
        kept += 1
        continue

    with rasterio.open(f) as src:
        left, bottom, right, top = INDIA_BOUNDS

        # Skip if no overlap
        b = src.bounds
        if (b.right < left or b.left > right or b.top < bottom or b.bottom > top):
            continue

        window = from_bounds(left, bottom, right, top, src.transform)

        # Ensure window inside raster
        window = window.intersection(rasterio.windows.Window(0, 0, src.width, src.height))

        if window.width <= 0 or window.height <= 0:
            continue

        data = src.read(1, window=window)
        transform = src.window_transform(window)

        meta = src.meta.copy()
        meta.update({
            "height": data.shape[0],
            "width": data.shape[1],
            "transform": transform,
            "compress": "lzw"
        })

        with rasterio.open(out_tile, "w", **meta) as dst:
            dst.write(data, 1)

        kept += 1

print("✅ Tiles kept after clipping:", kept)

# -----------------------------
# Step 2: Mosaic clipped tiles
# -----------------------------
clip_files = glob.glob(os.path.join(clipped_dir, "*.tif"))
print("Clipped tiles to mosaic:", len(clip_files))

src_list = [rasterio.open(fp) for fp in clip_files]

print("Mosaicking clipped tiles...")
mosaic, out_transform = merge(src_list)

for s in src_list:
    s.close()

# -----------------------------
# Save India DEM (BigTIFF)
# -----------------------------
print("Saving India DEM (BigTIFF)...")

with rasterio.open(clip_files[0]) as ref:
    out_meta = ref.meta.copy()

out_meta.update({
    "driver": "GTiff",
    "height": mosaic.shape[1],
    "width": mosaic.shape[2],
    "transform": out_transform,
    "count": 1,
    "compress": "lzw",
    "BIGTIFF": "YES"   # ✅ IMPORTANT
})

with rasterio.open(output_path, "w", **out_meta) as dest:
    dest.write(mosaic[0], 1)

print("✅ India DEM saved successfully:", output_path)
