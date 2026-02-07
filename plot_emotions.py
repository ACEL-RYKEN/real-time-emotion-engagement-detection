import pandas as pd
import matplotlib.pyplot as plt

df = pd.read_csv("emotion_log.csv")

# -----------------------------
# Plot engagement over time
# -----------------------------
plt.figure(figsize=(12, 5))

plt.plot(
    df["engagement_score"],
    alpha=0.4,
    label="Engagement (raw)"
)

plt.plot(
    df["engagement_score"].rolling(15).mean(),
    linewidth=2,
    label="Engagement (smoothed)"
)

plt.xlabel("Frame")
plt.ylabel("Engagement Score (0–100)")
plt.title("Engagement Over Time")
plt.legend()
plt.show()

# -----------------------------
# Session summary
# -----------------------------
print("Average engagement:", df["engagement_score"].mean())
print("Max engagement:", df["engagement_score"].max())
print("Min engagement:", df["engagement_score"].min())

# -----------------------------
# Emotion distribution
# -----------------------------
df["emotion"].value_counts().plot(
    kind="bar",
    title="Emotion Distribution"
)
plt.ylabel("Count")
plt.show()
