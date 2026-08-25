import time
import numpy as np
import pandas as pd
import json

from environmental_data import generate_sea_states
from loading import mudline_bending_stress_timeseries
from fatigue import compute_fatigue_damage


def build_dataset(n_samples: int = 5000, seed: int = 42,
                   duration_s: float = 600, dt: float = 0.5) -> pd.DataFrame:
    sea_states = generate_sea_states(n_samples=n_samples, seed=seed)

    records = []
    t0 = time.time()
    for i, row in sea_states.iterrows():
        t, sigma = mudline_bending_stress_timeseries(
            Hs=row.Hs, Tp=row.Tp, U=row.U, water_depth=row.water_depth,
            duration_s=duration_s, dt=dt,
        )
        damage = compute_fatigue_damage(sigma, duration_s=duration_s)
        records.append({
            "Hs": row.Hs,
            "Tp": row.Tp,
            "U": row.U,
            "water_depth": row.water_depth,
            "damage_per_year": damage["damage_per_year"],
            "n_cycles": damage["n_cycles"],
            "max_stress_range_mpa": damage["max_stress_range_mpa"],
        })
        if (i + 1) % 1000 == 0:
            print(f"  {i + 1}/{n_samples} sea states processed...")

    physics_runtime_s = time.time() - t0
    df = pd.DataFrame(records)
    df.attrs["physics_runtime_s"] = physics_runtime_s
    df.attrs["physics_runtime_per_sample_s"] = physics_runtime_s / n_samples
    return df

print("Building physics-based fatigue dataset...")
df = build_dataset(n_samples=5000)
print(f"\nDone in {df.attrs['physics_runtime_s']:.1f}s "
          f"({df.attrs['physics_runtime_per_sample_s']*1000:.2f} ms/sample)")
print(df.describe())
df.to_csv("data/fatigue_dataset.csv", index=False)

# Save the measured physics timing so generate_plots.py can use a value actually measured on THIS machine, not a hardcoded number
# from a different machine -- critical for the speedup comparison to be honest.
with open("physics_timing.json", "w") as f:
    json.dump({
        "physics_runtime_per_sample_ms": df.attrs["physics_runtime_per_sample_s"] * 1000,
        "n_samples": len(df),
        }, f, indent=2)
