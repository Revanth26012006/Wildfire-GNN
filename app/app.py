import sys, os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import streamlit as st
import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from torch_geometric.data import Data
from models.gnn_model import WildfireGCN
from risk_utils import auto_thresh, compute_risk_level
from spread_utils import compute_uv_from_speed_dir, compute_direction_bias

st.set_page_config(page_title="Wildfire GNN System", layout="wide")

# -------------------------------------------------
# Load Model
# -------------------------------------------------
@st.cache_resource
def load_model(in_channels):
    model = WildfireGCN(in_channels)
    model.load_state_dict(torch.load("checkpoints/wildfire_gnn.pt", map_location="cpu"))
    model.eval()
    return model

# -------------------------------------------------
# Sidebar
# -------------------------------------------------
page = st.sidebar.radio(
    "Select Mode",
    [
        "Next 24-Hour Risk Map",
        "Predict Specific Location",
        "Wind-Driven Spread Simulation"
    ]
)

# -------------------------------------------------
# COMMON LOAD
# -------------------------------------------------
latest_graph = sorted(
    [f for f in os.listdir("data/final") if f.startswith("graph_")]
)[-1]

data = torch.load(f"data/final/{latest_graph}", weights_only=False)
node_map = pd.read_csv("data/final/node_mapping.csv")
edges = pd.read_csv("data/processed/edges.csv")
edge_index = torch.tensor(edges.values.T, dtype=torch.long)

model = load_model(data.x.shape[1])

with torch.no_grad():
    logits = model(data.x, data.edge_index)
    base_probs = torch.sigmoid(logits).numpy()

# =================================================
# 1️⃣ NEXT 24-HOUR RISK MAP
# =================================================
if page == "Next 24-Hour Risk Map":

    st.title("🔥 Next 24-Hour Wildfire Risk")

    threshold = auto_thresh(base_probs)
    risk_levels = [compute_risk_level(p, base_probs) for p in base_probs]

    output = node_map.copy()
    output["risk_level"] = risk_levels

    colors = {
        "Low": "#2E86C1",
        "Moderate": "#F4D03F",
        "High": "#EB984E",
        "Extreme": "#C0392B"
    }

    fig, ax = plt.subplots(figsize=(8, 8))

    for level in ["Low", "Moderate", "High", "Extreme"]:
        subset = output[output["risk_level"] == level]
        ax.scatter(
            subset["lon"],
            subset["lat"],
            s=2,
            c=colors[level],
            label=level,
            alpha=0.6
        )

    ax.legend()
    st.pyplot(fig)

# =================================================
# 2️⃣ SPECIFIC LOCATION PREDICTION
# =================================================
elif page == "Predict Specific Location":

    st.title("📍 Specific Area Wildfire Risk")

    lat = st.number_input("Latitude", value=20.0)
    lon = st.number_input("Longitude", value=78.0)

    if st.button("Predict Risk"):

        node_map["dist"] = np.sqrt(
            (node_map["lat"] - lat) ** 2 +
            (node_map["lon"] - lon) ** 2
        )

        idx = node_map["dist"].idxmin()

        p = base_probs[idx]
        threshold = auto_thresh(base_probs)
        risk = compute_risk_level(p, base_probs)

        st.metric("Fire Probability", f"{p:.4f}")
        st.metric("Risk Level", risk)
        st.metric("Auto Threshold", f"{threshold:.4f}")

# =================================================
# 3️⃣ WIND-DRIVEN SPREAD SIMULATION (Improved)
# =================================================
else:

    st.title("🔥 Wind-Driven Fire Spread Simulation")

    st.markdown("### 🔥 Define Already Affected Area")

    ign_lat = st.number_input("Affected Area Center Latitude", 20.0)
    ign_lon = st.number_input("Affected Area Center Longitude", 80.0)
    ign_radius = st.slider("Affected Area Radius (km)", 1, 50, 15)

    st.markdown("### 🌬 Wind Conditions")

    wind_speed = st.slider("Wind Speed (m/s)", 0.0, 30.0, 12.0)
    wind_dir = st.slider("Wind Direction (°)", 0, 360, 90)

    spread_strength = st.slider("Spread Strength", 0.1, 1.0, 0.6)

    if st.button("Simulate Spread"):

        # Convert wind
        wind_u, wind_v = compute_uv_from_speed_dir(wind_speed, wind_dir)

        spread_probs = base_probs.copy()

        # Compute distance from affected region
        dist = np.sqrt(
            (node_map["lat"] - ign_lat) ** 2 +
            (node_map["lon"] - ign_lon) ** 2
        )

        # Convert km approx to degree scaling
        spread_scale = ign_radius * 0.01

        # ----------------------------------------
        # Apply Ignition Influence (distance decay)
        # ----------------------------------------
        ignition_boost = np.exp(-dist / (spread_scale + 1e-6))

        spread_probs += spread_strength * ignition_boost

        # ----------------------------------------
        # Apply Wind Directional Bias
        # ----------------------------------------
        for idx in range(len(node_map)):

            dx = node_map.loc[idx, "lon"] - ign_lon
            dy = node_map.loc[idx, "lat"] - ign_lat

            spread_vec = np.array([dx, dy])
            wind_vec = np.array([wind_u, wind_v])

            if np.linalg.norm(spread_vec) == 0:
                continue

            spread_vec = spread_vec / np.linalg.norm(spread_vec)
            wind_vec = wind_vec / (np.linalg.norm(wind_vec) + 1e-6)

            alignment = np.dot(spread_vec, wind_vec)

            if alignment > 0:
                spread_probs[idx] += 0.3 * alignment * wind_speed / 10.0

        spread_probs = np.clip(spread_probs, 0, 1)

        # ----------------------------------------
        # Risk Categorization
        # ----------------------------------------
        risk_levels = [
            compute_risk_level(p, spread_probs) for p in spread_probs
        ]

        output = node_map.copy()
        output["risk_level"] = risk_levels

        colors = {
            "Low": "#2E86C1",
            "Moderate": "#F4D03F",
            "High": "#EB984E",
            "Extreme": "#C0392B"
        }

        fig, ax = plt.subplots(figsize=(8, 8))

        for level in ["Low", "Moderate", "High", "Extreme"]:
            subset = output[output["risk_level"] == level]
            ax.scatter(
                subset["lon"],
                subset["lat"],
                s=2,
                c=colors[level],
                label=level,
                alpha=0.6
            )

        # Mark affected region
        ax.scatter(ign_lon, ign_lat, c="black", s=120, marker="x", label="Affected Area")

        ax.legend()
        st.pyplot(fig)

        st.success("🔥 Fire spread simulated based on affected region + wind")
