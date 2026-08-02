# Early Fault Detection in Wind Turbines — 3 Real Wind Farms

**Predictive maintenance on real SCADA data.** Given a turbine's sensor stream, the model answers:

> **Will a component fail within the next 14 days — while the turbine is still running normally?**

It's a binary classification problem with a prediction horizon, applied to the
**[CARE To Compare](https://zenodo.org/records/14006163)** benchmark — **89 turbine-years of real
10-minute SCADA data**, **36 turbines**, **3 wind farms**, with a logbook of confirmed failures.

| Wind farm | Turbines | Features | Notes |
|---|---|---|---|
| **A** | 5 (onshore, Portugal — EDP) | 86 | Sensors are **documented**, so results are physically interpretable |
| **B** | offshore, Germany | 257 | Anonymised sensors |
| **C** | offshore, Germany | 957 | Anonymised sensors |

Only `pandas` + `scikit-learn` are used (Logistic Regression baseline + Random Forest), so every
modelling step can be explained end to end.

---

## Key results

**Per farm** (Random Forest, validated by `GroupKFold` on held-out failure events):

| Farm | Positive rate | ROC-AUC | PR-AUC |
|---|---|---|---|
| A | 2.2% | **0.72** | 0.14 |
| B | 1.6% | 0.56 | 0.02 |
| C | 6.3% | 0.65 | 0.09 |

**The headline finding — not all failures are equally predictable.** On Farm A (where sensors are
named), a per-component detector shows that **gearbox failures are caught very reliably ~2 weeks
ahead**, while generator/hydraulic failures leave almost no SCADA fingerprint at this horizon:

| Component (Farm A) | Failure events | ROC-AUC | PR-AUC |
|---|---|---|---|
| **Gearbox** | 3 | **0.99** | 0.28 |
| Hydraulic | 6 | 0.60 | 0.01 |
| Generator | 2 | 0.45 | 0.01 |

![Detectability by component](reports/figures/care_03_by_component.png)

**Why the gearbox is predictable — and interpretable.** The model's most important signals are
exactly the ones an engineer would name: the **gearbox bearing and oil temperatures running hot
versus the turbine's own normal**.

![Gearbox feature importances](reports/figures/care_04_gearbox_importances.png)

The signal is visible directly, and the model turns it into an early warning that crosses the alert
threshold days before the failure:

![Degradation](reports/figures/care_05_degradation.png)
![Early warning](reports/figures/care_06_early_warning.png)

---

## Approach

| Step | What | Why |
|---|---|---|
| **Label** | Positive = the **14 days before** a confirmed failure, while the turbine is still operating (status normal/derated/idling) | Predicts a failure *brewing*, not one that already stopped the turbine |
| **Features** | Per sensor: level, **deviation from the turbine's own healthy baseline (z-score)**, smoothed z-score, variability, short-term trend | Absolute values aren't comparable across turbines; "hotter than its own normal" is |
| **Validation** | `GroupKFold` by **event** (each fold tested on failures it never saw) | Honest, leakage-free estimate of real-world skill |
| **Models** | Logistic Regression → Random Forest | Simple, transparent, interpretable |
| **Metrics** | **PR-AUC** (rare events) + ROC-AUC | Accuracy is meaningless when <2% of rows are positive |

---

## Architecture

The raw dataset is ~17 GB, so the heavy work is split from the analysis:

```
CARE zip ──► build_features.py ──►  data/processed/*.parquet  ──►  notebook (model + results)
             (read, downsample,       (compact, per farm)            pandas + scikit-learn
              baseline z-scores,
              rolling features)
```

- **`build_features.py`** reads every event CSV straight from the zip, keeps the reliable `*_avg`
  channels, downsamples to ~hourly, builds baseline-deviation + rolling features, labels the 14-day
  run-up, and writes one small Parquet per farm.
- **`notebooks/wind_turbine_failure_prediction.ipynb`** loads those Parquet files and does all the
  modelling, evaluation and plots.

---

## Reproduce it

```bash
python -m venv .venv && .venv\Scripts\activate        # Windows (built on Python 3.14)
pip install -r requirements.txt

# 1. Download CARE To Compare (v6) and put the zip in data/:
#    https://zenodo.org/records/14006163   ->   data/CARE_To_Compare.zip
python build_features.py A B C                          # -> data/processed/*.parquet

# 2. Run the notebook
jupyter lab notebooks/wind_turbine_failure_prediction.ipynb
```

The dataset (~17 GB raw, hundreds of MB processed) is **not** committed — the notebook ships with its
outputs so results are visible on GitHub without downloading anything.

---

## Project structure

```
wind-turbine-failure-prediction/
├─ notebooks/wind_turbine_failure_prediction.ipynb   # the analysis (start here)
├─ build_features.py        # raw CARE zip -> compact per-farm feature tables
├─ requirements.txt
├─ reports/figures/         # figures shown above
└─ data/                    # raw zip + processed parquet (git-ignored)
```

---

## Limitations & next steps

- **Few confirmed failures** (tens of events), so per-component numbers are indicative, not precise.
- **Farms B/C are anonymised**, so their signals can't be tied to a physical cause.
- A **14-day horizon** is a deliberate choice; shorter is easier, longer is harder.
- **Next:** calibrate the alert threshold to maintenance cost, add vibration channels where
  available, and score turbines continuously with periodic retraining as new failures are confirmed.
