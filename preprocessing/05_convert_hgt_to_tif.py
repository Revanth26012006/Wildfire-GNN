import os
import glob
import rasterio

input_dir = "data/raw/dem/hgt"
output_dir = "data/raw/dem/tiff"

os.makedirs(output_dir, exist_ok=True)

hgt_files = glob.glob(os.path.join(input_dir, "*.hgt"))

for f in hgt_files:
    out = os.path.join(output_dir, os.path.basename(f).replace(".hgt", ".tif"))

    if os.path.exists(out):
        continue

    with rasterio.open(f) as src:
        profile = src.profile
        data = src.read(1)

        profile.update(driver="GTiff")

        with rasterio.open(out, "w", **profile) as dst:
            dst.write(data, 1)

    print("Converted:", os.path.basename(f))

print("✅ All HGT converted to GeoTIFF")
