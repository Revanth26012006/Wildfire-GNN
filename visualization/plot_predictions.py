import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("data/final/predictions_next_day.csv")

colors = {
    "Low": "#2E86C1",
    "Moderate": "#F4D03F",
    "High": "#EB984E",
    "Extreme": "#C0392B"
}

plt.figure(figsize=(12, 10))

for level in ["Low", "Moderate", "High", "Extreme"]:
    subset = df[df["risk_level"] == level]
    plt.scatter(
        subset["lon"],
        subset["lat"],
        s=2,
        c=colors[level],
        label=level,
        alpha=0.6
    )

plt.title("Predicted Wildfire Risk Map")
plt.xlabel("Longitude")
plt.ylabel("Latitude")
plt.legend()
plt.tight_layout()
plt.show()
