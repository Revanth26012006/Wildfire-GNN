import pandas as pd
import matplotlib.pyplot as plt

pred = pd.read_csv("data/final/predictions_next_day.csv")
fire = pred[pred["predicted_fire"] == 1]

plt.figure(figsize=(10, 10))

plt.scatter(pred["lon"], pred["lat"], s=1)
plt.scatter(fire["lon"], fire["lat"], s=10)

plt.title("Predicted Wildfire Risk Map (Next 24 Hours)")
plt.xlabel("Longitude")
plt.ylabel("Latitude")

plt.savefig("results/prediction_map.png", dpi=300)
print("✅ Saved map: results/prediction_map.png")
