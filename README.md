# Wildfire Prediction System using Graph Neural Networks (GNN)

## Overview
This project predicts wildfire-prone regions for the next 24 hours using:
- ERA5-Land meteorological data (wind, temperature, precipitation)
- FIRMS historical wildfire points
- MODIS NDVI vegetation index
- SRTM DEM terrain features (elevation, slope)

## Pipeline
### Step 1: Graph Construction
- Build India grid nodes
- Build edges using adjacency

### Step 2: Feature Engineering
- Map ERA5 features to nodes
- Map NDVI to nodes
- Map DEM elevation/slope to nodes
- Generate fire labels from FIRMS
- Merge all features into final dataset

### Step 3: PyTorch Geometric Dataset
- Convert daily node features + graph into PyG `.pt` files

### Step 4: Train GNN
- GCN model trained for wildfire classification

### Step 5: Prediction
- Predict wildfire risk for next 24 hours

## How to Run
```bash
python preprocessing/01_create_grid.py
python preprocessing/06_build_graph.py
python preprocessing/03_process_era5.py
python preprocessing/10_merge_all_features.py

python training/01_build_pyg_dataset.py
python training/02_train_gnn.py
python training/03_evaluate.py

python prediction/predict_next_day.py
python visualization/save_prediction_map.py
python -m streamlit run app/app.py