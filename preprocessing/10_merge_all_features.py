import glob
import pandas as pd

# ---------------------------
# Load ERA5 monthly weather CSVs
# ---------------------------
weather_files = sorted(glob.glob("data/processed/weather_2022_*.csv"))

if len(weather_files) == 0:
    raise FileNotFoundError(
        "❌ No weather_2022_*.csv files found. Run preprocessing/03_process_era5.py first."
    )

print("✅ Weather files found:", len(weather_files))

weather = pd.concat([pd.read_csv(f) for f in weather_files], ignore_index=True)
print("✅ Weather rows:", len(weather))

# ---------------------------
# Load static node features
# ---------------------------
ndvi = pd.read_csv("data/processed/node_ndvi.csv")
dem = pd.read_csv("data/processed/node_dem.csv")

# slope optional
slope_path = "data/processed/node_slope.csv"
try:
    slope = pd.read_csv(slope_path)
    has_slope = True
    print("✅ Slope file found")
except:
    has_slope = False
    print("⚠️ node_slope.csv not found, skipping slope merge")

# ---------------------------
# Load fire labels (node_id + date)
# ---------------------------
fire = pd.read_csv("data/processed/fire_labels.csv")

# ---------------------------
# Merge all features
# ---------------------------
df = weather.merge(ndvi, on="node_id", how="left") \
            .merge(dem, on="node_id", how="left")

if has_slope:
    df = df.merge(slope, on="node_id", how="left")

df = df.merge(fire, on=["node_id", "date"], how="left")

df["fire"] = df["fire"].fillna(0).astype(int)

# ---------------------------
# Save final dataset
# ---------------------------
df.to_csv("data/processed/node_features.csv", index=False)

print("🎉 Step 2F completed: data/processed/node_features.csv saved")
print("Final rows:", len(df))
