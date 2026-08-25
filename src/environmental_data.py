import numpy as np
import pandas as pd


def generate_sea_states(n_samples: int = 5000, seed: int = 42) -> pd.DataFrame:
   
    rng = np.random.default_rng(seed)

    # Wind speed: Weibull distribution, typical offshore shape/scale params
    U = rng.weibull(a=2.0, size=n_samples) * 9.0
    U = np.clip(U, 0.5, 35.0)

    # Hs correlated with wind speed (wind-driven sea approximation) + noise
    # Empirical relation: Hs_base = 0.06 * U^1.6, tuned so mean Hs lands around 1.5-2m at typical U (~7.9 m/s)
    Hs_base = 0.06 * U**1.6
    Hs = Hs_base + rng.gamma(shape=1.5, scale=0.3, size=n_samples)
    Hs = np.clip(Hs, 0.1, 12.0)

    # Peak period from Hs via approximate JONSWAP relation Tp ~ 4.0 * sqrt(Hs)
    Tp = 4.0 * np.sqrt(Hs) + rng.normal(0, 0.1, size=n_samples)
    Tp = np.clip(Tp, 2.5, 18.0)

    # Water depth: fixed for a representative fixed-bottom monopile site
    water_depth = np.full(n_samples, 30.0)  # meters

    df = pd.DataFrame({
        "Hs": Hs,
        "Tp": Tp,
        "U": U,
        "water_depth": water_depth,
    })
    return df


df = generate_sea_states()
print(df.describe())
df.to_csv("data/sea_states.csv", index=False)
