import zipfile
import os

def extract_all_dem_zips(zip_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)

    extracted = os.listdir(out_dir)

    for file in os.listdir(zip_dir):
        if file.endswith(".zip"):
            hgt_name = file.replace(".zip", ".hgt")

            if hgt_name in extracted:
                continue   # already extracted

            path = os.path.join(zip_dir, file)

            with zipfile.ZipFile(path, 'r') as z:
                z.extractall(out_dir)

            print(f"Extracted: {file}")

    print("✅ All DEM tiles extracted.")
