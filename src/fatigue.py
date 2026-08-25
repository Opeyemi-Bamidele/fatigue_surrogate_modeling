import numpy as np
import rainflow

# DNV-GL "D" curve parameters (simplified single-slope, in-air) 
# N = A * S^-m   (S in MPa)
SN_LOG_A = 12.164   # log10(A) for D-curve, m=3 (typical structural steel welds)
SN_M = 3.0


def sn_curve_cycles_to_failure(stress_range_mpa: np.ndarray) -> np.ndarray:

    stress_range_mpa = np.clip(stress_range_mpa, 1e-3, None)  # avoid div-by-zero
    log_N = SN_LOG_A - SN_M * np.log10(stress_range_mpa)
    return 10 ** log_N


def compute_fatigue_damage(sigma_pa: np.ndarray, duration_s: float) -> dict:
   
    sigma_mpa = sigma_pa / 1e6
    cycles = list(rainflow.count_cycles(sigma_mpa))
    # rainflow.count_cycles returns (range, count) pairs (mean removed by default)

    if not cycles:
        return {
            "damage_this_period": 0.0,
            "damage_per_year": 0.0,
            "n_cycles": 0,
            "max_stress_range_mpa": 0.0,
        }

    ranges = np.array([c[0] for c in cycles])
    counts = np.array([c[1] for c in cycles])

    N_failure = sn_curve_cycles_to_failure(ranges)
    damage_per_cycle_group = counts / N_failure
    total_damage = damage_per_cycle_group.sum()

    seconds_per_year = 365.25 * 24 * 3600
    damage_per_year = total_damage * (seconds_per_year / duration_s)

    return {
        "damage_this_period": float(total_damage),
        "damage_per_year": float(damage_per_year),
        "n_cycles": int(counts.sum()),
        "max_stress_range_mpa": float(ranges.max()),
    }
