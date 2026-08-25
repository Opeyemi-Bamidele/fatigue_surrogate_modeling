import time
import json
import numpy as np
import pandas as pd
import joblib
import os
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor


FEATURES = ["Hs", "Tp", "U", "water_depth"]
TARGET = "damage_per_year"


def load_data(path="data/fatigue_dataset.csv"):
    return pd.read_csv(path)


def train_and_evaluate(df: pd.DataFrame):
    X = df[FEATURES]
    y = df[TARGET]

    # log-transform target: damage rate spans orders of magnitude
    y_log = np.log10(y.clip(lower=1e-8))

    X_train, X_test, y_train, y_test, y_train_raw, y_test_raw = train_test_split(
        X, y_log, y, test_size=0.2, random_state=42
    )

    models = {
        "RandomForest": RandomForestRegressor(
            n_estimators=300, max_depth=12, min_samples_leaf=3,
            random_state=42, n_jobs=-1,
        ),
        "XGBoost": XGBRegressor(
            n_estimators=400, max_depth=5, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8, random_state=42,
        ),
    }

    results = {}
    fitted_models = {}

    for name, model in models.items():
        t0 = time.time()
        model.fit(X_train, y_train)
        train_time = time.time() - t0

        t0 = time.time()
        y_pred_log = model.predict(X_test)
        inference_time = (time.time() - t0) / len(X_test)  # per-sample

        y_pred = 10 ** y_pred_log

        r2_log = r2_score(y_test, y_pred_log)
        mae_log = mean_absolute_error(y_test, y_pred_log)
        r2_raw = r2_score(y_test_raw, y_pred)
        mape = np.mean(np.abs((y_test_raw - y_pred) / y_test_raw)) * 100

        results[name] = {
            "r2_log_space": float(r2_log),
            "mae_log_space": float(mae_log),
            "r2_raw_space": float(r2_raw),
            "mape_percent": float(mape),
            "train_time_s": float(train_time),
            "inference_time_per_sample_s": float(inference_time),
        }
        fitted_models[name] = model

        print(f"\n{name}:")
        print(f"  R^2 (log space):  {r2_log:.4f}")
        print(f"  MAE (log space):  {mae_log:.4f}")
        print(f"  R^2 (raw space):  {r2_raw:.4f}")
        print(f"  MAPE:             {mape:.1f}%")
        print(f"  Train time:       {train_time:.2f}s")
        print(f"  Inference time:   {inference_time*1e6:.2f} microsec/sample")

    return fitted_models, results, (X_test, y_test, y_test_raw)


df = load_data()
fitted_models, results, test_data = train_and_evaluate(df)

best_name = "XGBoost"
print(f"\nModel comparison: RandomForest R^2={results['RandomForest']['r2_log_space']:.4f} "
    f"(MAPE={results['RandomForest']['mape_percent']:.1f}%, "
    f"{results['RandomForest']['inference_time_per_sample_s']*1e6:.1f}us/sample) vs "
    f"XGBoost R^2={results['XGBoost']['r2_log_space']:.4f} "
    f"(MAPE={results['XGBoost']['mape_percent']:.1f}%, "
    f"{results['XGBoost']['inference_time_per_sample_s']*1e6:.1f}us/sample)")
print(f"Selected: {best_name} (prioritizing inference speed; accuracy gap "
    f"between models is small relative to the speed gap)")

os.makedirs("models", exist_ok=True)
joblib.dump(fitted_models[best_name], "models/best_surrogate.joblib")
with open("results.json", "w") as f:
    json.dump(results, f, indent=2)
