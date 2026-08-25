# Surrogate Modeling from Physics-Generated Data for Rapid Fatigue Damage Prediction in Offshore Wind Monopiles

A machine learning surrogate model that predicts structural fatigue damage
rate in offshore wind turbine monopile foundations directly from sea-state
parameters (wave height, wave period, wind speed) — bypassing the need for a
full hydrodynamic loading + rainflow counting simulation for every
prediction. Physics is used to generate the training labels (via simulation);
the model itself is a standard data-driven regressor learning to approximate
that simulation, not a physics-constrained architecture.

**Motivation:** Structural fatigue is a primary design driver for offshore
wind foundations, and full physics-based fatigue assessment (time-domain
loading simulation + cycle counting + damage accumulation) is computationally
expensive. This project asks: *can a machine learning model, trained on a
physics-generated dataset, approximate fatigue damage accurately enough to be
useful for rapid screening, site assessment, or maintenance scheduling —
without running the full simulation every time?*

Result: **R² = 0.9936** (log space) / **4.7% MAPE**, at **~658x** inference
speedup over the physics-based baseline in the reference run documented in
this repo (`physics_timing.json` + `results.json`, both measured together
on the same machine in the same session). This figure is genuinely
hardware-dependent — independent runs during development observed speedups
from roughly 35x (RandomForest, various machines) up to 658x (XGBoost).
Regenerate the pipeline yourself and check your own generated
`physics_timing.json`/`results.json` for the number that applies to your
own hardware, rather than treating any single figure here as a guarantee.

> **How to read these numbers:** R² and MAPE are evaluated against
> *physics-simulation-generated labels*, not measured offshore fatigue data.
> This measures how well the ML model approximates the simplified physics
> model implemented in this repo — not how well either one predicts
> real-world fatigue damage. See [Limitations](#limitations--honest-caveats)
> for what the underlying physics model does and doesn't capture.

![Predicted vs Actual](figures/predicted_vs_actual.png)

## Research Contribution

This project demonstrates a physics-to-ML surrogate framework for rapid
fatigue-damage estimation of offshore wind monopile foundations. Rather than
replacing the underlying engineering model, machine learning is trained on
physics-generated fatigue labels to approximate a computationally expensive
simulation at substantially lower inference cost — a pattern applicable
beyond this specific problem to any engineering domain where physics-based
assessment is accurate but too slow for real-time or large-scale use (e.g.
rapid site screening across many candidate locations, or continuous
structural health monitoring).

## Background & Motivation

This project sits at the intersection of civil/structural engineering and
data science, applied to offshore renewable energy. Offshore wind foundations
(monopiles, jackets) are subject to combined wind and wave loading that
drives cyclic stress and long-term fatigue damage; understanding and
predicting this is central to both structural design and asset management
of offshore renewable energy systems.

## Methodology

```mermaid
flowchart TD
    A[Synthetic sea-state generation<br/>Hs, Tp, U] --> B[Wave loading<br/>Morison equation]
    A --> C[Wind loading<br/>quasi-static thrust]
    B --> D[Mudline bending<br/>stress time history]
    C --> D
    D --> E[Rainflow counting]
    E --> F[Miner's rule + S-N curve]
    F --> G[Physics-based fatigue<br/>damage rate label]
    G --> H[Training dataset<br/>Hs, Tp, U to damage_per_year]
    H --> I[Random Forest / XGBoost<br/>surrogate model]
    I --> J[Fast fatigue prediction<br/>~150-660x speedup, machine-dependent]
```

The pipeline has three stages:

### 1. Synthetic sea-state generation (`src/environmental_data.py`)
Significant wave height (Hs), peak wave period (Tp), and mean wind speed (U)
are sampled from distributions loosely calibrated to published North Sea
offshore wind site statistics (Weibull wind speeds, wind-driven wave height
correlation, JONSWAP-type Tp-Hs relation).

> **Why synthetic data?** Real long-term metocean + turbine structural
> response datasets are largely proprietary (held by operators/OEMs) or
> require data-sharing agreements. Using a physically-grounded synthetic
> generator keeps this project fully open and reproducible. Swapping in real
> buoy/reanalysis data (e.g. from the Copernicus Marine Service or a national
> met office) only requires replacing `generate_sea_states()` with a loader
> that returns the same schema.

### 2. Physics-based loading & fatigue baseline (`src/loading.py`, `src/fatigue.py`)
For each sea state:
- Hydrodynamic loading on a representative monopile is computed via the
  **Morison equation** under linear (Airy) wave theory, integrated over water
  depth to get an overturning moment at the mudline.
- A simplified quasi-static **wind thrust** contribution is added, using a
  crude thrust-coefficient curve.
- The resulting mudline bending stress time history is **rainflow counted**
  (`rainflow` package) to extract stress cycles.
- Cumulative fatigue damage is computed via **Miner's rule** against a
  DNV-GL "D" S-N curve, giving a physics-based `damage_per_year` label.

> **Development note:** the orbital acceleration term (`du/dt`, driving the
> Morison inertia force) was re-derived symbolically from the velocity
> formula during development, which caught a sign error in an earlier
> version of this code (`+sin(ωt)` instead of the calculus-correct
> `-sin(ωt)`, since d/dt[cos(ωt)] = -ω·sin(ωt)). All dataset, model, and
> figure outputs in this repo reflect the corrected formula.

### 3. ML surrogate model (`src/train_model.py`)
Random Forest and XGBoost regressors are trained to predict `damage_per_year`
directly from `(Hs, Tp, U, water_depth)`, using a log-transformed target
(damage rate spans several orders of magnitude). **XGBoost is selected as
the primary model despite RandomForest achieving marginally better accuracy**
in this run (R²=0.9986 vs 0.9936, MAPE=2.8% vs 4.7%) — both comfortably
exceed R²>0.99, so the practical accuracy gap is small, while XGBoost's
inference speed advantage is roughly an order of magnitude larger
(~3.1µs vs ~57µs per sample on the author's machine). Since the project's
goal is a *rapid* surrogate for screening/scheduling use cases, speed is
weighted more heavily than the last percentage point of accuracy — a
deliberate choice, not an automatic argmax (see `train_model.py` for the
documented rationale).

## Results

Reported numbers below are from the repo author's own machine (see
`results.json` and `physics_timing.json` in this repo for the exact figures
backing these).

| Model | R² (log space) | MAPE | Train time | Inference time/sample |
|---|---|---|---|---|
| Random Forest | **0.9986** | **2.8%** | 0.58s | 56.7 µs |
| **XGBoost (selected)** | 0.9936 | 4.7% | 0.26s | **3.1 µs** |

Physics simulation baseline measured **2.06 ms/sample** on this machine
(see `physics_timing.json`, regenerated fresh by `dataset_builder.py` on
every run — never hardcoded). That gives the XGBoost surrogate roughly
**658x** faster inference here; RandomForest gives roughly **36x** — smaller,
but still substantial, with somewhat better accuracy (2.8% vs 4.7% MAPE).

**This number is not universal.** Across development and testing on two
different machines, observed physics simulation timing ranged from
**1.36 to 2.39 ms/sample**, and observed XGBoost speedup ranged from
roughly **160x to 660x** depending on hardware and system load at the time.
The exact multiple depends heavily on your CPU, so treat any single number
here as illustrative rather than guaranteed — rerun the pipeline yourself
and check your own `physics_timing.json` and `results.json` for the number
that actually applies to your machine.

![Feature Importance](figures/feature_importance.png)

Significant wave height (Hs) dominates the model's predictions, consistent
with the physics (drag/inertia both scale with wave-driven velocity and
acceleration). Peak period (Tp) is the second most influential feature here
— notably higher than in earlier iterations of this dataset, likely because
Tp is generated as a tight, low-noise function of Hs
(`Tp ≈ 4·sqrt(Hs) + small noise`), making it nearly redundant with Hs and
giving the model two highly correlated features to split on interchangeably.
Wind speed (U) contributes less than Hs/Tp despite driving the (larger)
wind moment contribution — plausibly because U's relationship to Hs in the
sea-state generator already encodes much of its signal indirectly through
Hs. Water depth shows zero importance because it was held constant across
the synthetic dataset — see Limitations.

![Speed Comparison](figures/speed_comparison.png)

## Limitations & Honest Caveats

This is a student-level engineering/ML exploration, not a validated design
tool. Key simplifications:

- **Single-frequency wave approximation:** loading uses a regular wave
  approximation driven by Hs/Tp rather than a full spectral (e.g. JONSWAP)
  decomposition of an irregular sea state. This captures first-order
  magnitude effects but not the full frequency content of real sea states.
- **Constant water depth:** all samples use a fixed 30m depth, so the model
  hasn't actually learned a water-depth effect — this is a natural extension
  (vary depth across samples) rather than a finding that depth doesn't
  matter.
- **Simplified wind loading:** wind thrust uses a crude quasi-static
  approximation, not a full aeroelastic turbine model (e.g. OpenFAST).
- **Synthetic training data:** while statistically grounded, this is not
  measured field data. Real-world validation against actual SCADA or
  monitoring data would be the natural next step.
- **Single S-N curve, single structure geometry:** results are specific to
  the assumed monopile diameter, wall thickness, and DNV-GL D-curve; a real
  assessment would consider multiple structural details and safety factors.

These are documented deliberately — the goal of this project is to
demonstrate the ML/physics integration methodology, not to produce a
production-ready fatigue assessment tool.

## Repository Structure

```
├── src/
│   ├── environmental_data.py   # Synthetic sea-state generator
│   ├── loading.py                # Morison equation + wind loading physics
│   ├── fatigue.py                # Rainflow counting + Miner's rule
│   ├── dataset_builder.py        # Builds full physics-labeled dataset
│   ├── train_model.py            # Trains & evaluates ML surrogate models
│   └── generate_plots.py         # Produces analysis figures
├── data/
│   └── fatigue_dataset.csv       # Generated dataset (sea state -> damage rate)
├── figures/                      # Output plots
├── requirements.txt
└── README.md
```

## Reproducibility

- **Python:** 3.12.3
- **Key package versions:** numpy 2.4.4, pandas 3.0.2, scikit-learn 1.8.0,
  xgboost 3.4.0, rainflow 3.2.0, joblib 1.5.3, matplotlib 3.10.8,
  seaborn 0.13.2 (see `requirements.txt` for minimum compatible versions)
- **Dataset:** 5000 synthetic sea states, fixed random seed = 42
- **Train/test split:** 80/20, `random_state=42`
- **Timing methodology:** physics simulation timed as wall-clock time per
  sample averaged over the full 5000-sample dataset build in
  `dataset_builder.py`, which saves the result to `physics_timing.json`
  fresh on every run. ML inference is timed as wall-clock time per sample
  over the held-out test set in `train_model.py`. `generate_plots.py` reads
  `physics_timing.json` rather than using a fixed number, so the speedup
  figure it reports is always genuinely measured on whichever machine last
  ran the pipeline — not copied from this README or any other machine.
  Run `dataset_builder.py` then `train_model.py` then `generate_plots.py`
  in sequence to get a number specific to your own hardware. Timing is
  hardware-dependent and varies run to run — treat any single number as directionally
  representative of the relative speedup, not a universal benchmark.

## Running It

```bash
pip install -r requirements.txt
cd src
python environmental_data.py    # generates data/sea_states.csv
python dataset_builder.py       # builds data/fatigue_dataset.csv
python train_model.py           # trains models, saves best one
python generate_plots.py        # generates figures/
```

## Future Work

- Replace synthetic sea states with real buoy/reanalysis metocean data
- Full spectral (JONSWAP) irregular wave simulation instead of regular-wave approximation
- Vary water depth, monopile geometry, and structural details across samples
- Extend to floating foundation concepts and mooring line fatigue
- Physics-informed loss functions / hybrid modeling rather than a pure black-box surrogate

## License

MIT — see [LICENSE](LICENSE)
