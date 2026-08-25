import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 300

FEATURES = ["Hs", "Tp", "U", "water_depth"]
TARGET = "damage_per_year"

df = pd.read_csv("data/fatigue_dataset.csv")
model = joblib.load("models/best_surrogate.joblib")
with open("results.json") as f:
    results = json.load(f)

X = df[FEATURES]
y = df[TARGET]
y_log = np.log10(y.clip(lower=1e-8))

X_train, X_test, y_train, y_test, y_train_raw, y_test_raw = train_test_split(
     X, y_log, y, test_size=0.2, random_state=42
    )

y_pred_log = model.predict(X_test)
y_pred = 10 ** y_pred_log

# Plot 1: Predicted vs Actual
fig, ax = plt.subplots(figsize=(6, 6))
ax.scatter(y_test_raw, y_pred, alpha=0.4, s=15, color="#2563eb")
lims = [min(y_test_raw.min(), y_pred.min()), max(y_test_raw.max(), y_pred.max())]
ax.plot(lims, lims, "r--", lw=1.5, label="Perfect prediction")
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlabel("Physics-based damage rate (per year)")
ax.set_ylabel("ML-predicted damage rate (per year)")
ax.set_title("XGBoost Surrogate vs. Physics Baseline\n"
                f"R² (log space) = {results['XGBoost']['r2_log_space']:.4f}")
ax.legend()
plt.tight_layout()
plt.savefig("figures/predicted_vs_actual.png")
plt.show()

# Plot 2: Residuals
residuals = y_pred_log - y_test
fig, ax = plt.subplots(figsize=(6, 4))
sns.histplot(residuals, bins=40, kde=True, color="#2563eb", ax=ax)
ax.axvline(0, color="red", linestyle="--", lw=1.5)
ax.set_xlabel("Residual (log10 predicted - log10 actual damage rate)")
ax.set_title("Prediction Residuals (log space)")
plt.tight_layout()
plt.savefig("figures/residuals.png")
plt.show()

# Plot 3: Feature importance
importances = model.feature_importances_
fig, ax = plt.subplots(figsize=(6, 4))
order = np.argsort(importances)
ax.barh(np.array(FEATURES)[order], importances[order], color="#2563eb")
ax.set_xlabel("Feature importance")
ax.set_title("XGBoost Feature Importance for Fatigue Damage Prediction")
plt.tight_layout()
plt.savefig("figures/feature_importance.png")
plt.show()

# Plot 4: Speed comparison
# Load physics timing as actually measured on THIS machine during the
# dataset_builder.py run -- never hardcode this, since timing is
# hardware-dependent and a hardcoded value silently becomes wrong (and
# misleading) on any other machine.
with open("physics_timing.json") as f:
    physics_timing = json.load(f)
physics_time_ms = physics_timing["physics_runtime_per_sample_ms"]
ml_time_ms = results["XGBoost"]["inference_time_per_sample_s"] * 1000
fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(["Physics simulation\n(Morison + rainflow)", "ML surrogate\n(XGBoost)"],
                [physics_time_ms, ml_time_ms], color=["#dc2626", "#16a34a"])
ax.set_ylabel("Time per sample (ms)")
ax.set_yscale("log")
ax.set_title(f"Speed Comparison: {physics_time_ms/ml_time_ms:.0f}x speedup")
for bar, val in zip(bars, [physics_time_ms, ml_time_ms]):
    ax.text(bar.get_x() + bar.get_width()/2, val, f"{val:.4f} ms",
        ha="center", va="bottom", fontsize=9)
plt.tight_layout()
plt.savefig("figures/speed_comparison.png")
plt.show()

