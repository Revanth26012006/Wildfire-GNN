import sys, os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import glob
import xarray as xr
import pandas as pd
import numpy as np

# -----------------------------
# Load nodes
# -----------------------------
nodes = pd.read_csv("data/processed/nodes.csv")

node_ids = nodes["node_id"].values
node_lats = nodes["lat"].values
node_lons = nodes["lon"].values

# -----------------------------
# ERA5 monthly files
# -----------------------------
era5_files = sorted(glob.glob("data/raw/era5/*.nc"))

if len(era5_files) == 0:
    raise FileNotFoundError("❌ No ERA5 .nc files found in data/raw/era5/")

print("✅ ERA5 monthly files found:", len(era5_files))

os.makedirs("data/processed", exist_ok=True)

# -----------------------------
# Process each ERA5 month file
# -----------------------------
for f in era5_files:
    print("\nProcessing:", f)

    ds = xr.open_dataset(f, engine="netcdf4")

    # ERA5 time variable may be 'time' or 'valid_time'
    if "time" in ds.variables:
        times = pd.to_datetime(ds["time"].values)
    elif "valid_time" in ds.variables:
        times = pd.to_datetime(ds["valid_time"].values)
    else:
        raise KeyError("❌ No time variable found (expected 'time' or 'valid_time')")

    era_lats = ds["latitude"].values
    era_lons = ds["longitude"].values

    # Precompute nearest indices for all nodes
    lat_idx = np.abs(era_lats.reshape(-1, 1) - node_lats).argmin(axis=0)
    lon_idx = np.abs(era_lons.reshape(-1, 1) - node_lons).argmin(axis=0)

    rows = []

    for t in range(len(times)):
        date_str = str(times[t].date())

        # Extract full grids
        t2m = ds["t2m"][t].values - 273.15
        u10 = ds["u10"][t].values
        v10 = ds["v10"][t].values
        tp  = ds["tp"][t].values

        for i in range(len(node_ids)):
            rows.append([
                int(node_ids[i]),
                date_str,
                float(t2m[lat_idx[i], lon_idx[i]]),
                float(u10[lat_idx[i], lon_idx[i]]),
                float(v10[lat_idx[i], lon_idx[i]]),
                float(tp[lat_idx[i], lon_idx[i]])
            ])

    df = pd.DataFrame(rows, columns=[
        "node_id", "date", "temperature", "wind_u", "wind_v", "precipitation"
    ])

    # Output file name based on first timestamp
    month = times[0].strftime("%Y_%m")
    out_path = f"data/processed/weather_{month}.csv"

    df.to_csv(out_path, index=False)
    print("✅ Saved:", out_path)

print("\n🎉 Step 2B completed: ERA5 mapped to nodes for all months")
