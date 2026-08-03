# Early Fault Detection in Wind Turbines

**Predictive maintenance on real SCADA data.** Given a wind turbine's sensor stream, the model
answers:

> **Will a component fail within the next 14 days — while the turbine is still running normally?**

A binary classification problem with a prediction horizon, on the **EDP open wind farm** (5 onshore
turbines, Portugal; 10-minute SCADA + a logbook of confirmed failures), taken from the
[CARE To Compare](https://zenodo.org/records/14006163) dataset.

**The whole project is one notebook**, using only `pandas` + `scikit-learn`.

---

## Key results

| Model | ROC-AUC | PR-AUC |
|---|---|---|
| Logistic Regression | 0.61 | 0.021 |
| **Random Forest** | **0.68** | 0.088 |
| *(baseline = positive rate)* | — | *0.015* |

**The headline finding — not all failures are equally predictable.** Breaking down the same
detector by component shows that **gearbox failures leave the clearest signal**, while generator
and hydraulic failures are much harder to anticipate at this horizon:

| Component | Failure events | ROC-AUC | PR-AUC |
|---|---|---|---|
| **Gearbox** | 3 | **0.98** | 0.207 |
| Hydraulic | 6 | 0.65 | 0.014 |
| Generator | 2 | 0.49 | 0.004 |

![Detectability by component](reports/figures/02_by_component.png)

The gearbox-bearing temperature signal is visible directly, and the model turns it into an early
warning about 10 days before failure:

![Degradation](reports/figures/04_degradation.png)
![Early warning](reports/figures/05_early_warning.png)

---

## How it works

| Step | What | Why |
|---|---|---|
| **Feature** | Each sensor → its **deviation from the turbine's own healthy normal** (z-score), smoothed, and its trend | A raw temperature isn't comparable across turbines; "hotter than *its own* normal" is |
| **Label** | Positive = the **14 days before** a confirmed failure, while the turbine is still operating | Predicts a failure *brewing*, not one that already stopped the turbine |
| **Validation** | `GroupKFold` by **event** — each fold tested on failures it never saw | Honest, leakage-free estimate |
| **Models** | Logistic Regression → Random Forest | Simple, transparent, interpretable |
| **Metrics** | **PR-AUC** (rare events) + ROC-AUC | Accuracy is meaningless when ~1.5% of rows are positive |

*(Only the reliable 10-minute average channels are used; the model reads them straight from the
dataset — no separate preprocessing scripts.)*

---

## Run it

```bash
python -m venv .venv && .venv\Scripts\activate        # Windows (built on Python 3.14)
pip install -r requirements.txt

# Download CARE To Compare (v6), unzip it inside data/, and keep Wind Farm A:
#   data/CARE_To_Compare/Wind Farm A/
jupyter lab notebooks/wind_turbine_failure_prediction.ipynb   # then Run All
```

The notebook reads Wind Farm A from the extracted data folder. The dataset is **not** committed
(it's large); the notebook ships with its outputs, so results are visible on GitHub without
downloading anything.

---

## Project structure

```
wind-turbine-failure-prediction/
├─ notebooks/wind_turbine_failure_prediction.ipynb   # the whole project
├─ requirements.txt
├─ reports/figures/         # figures shown above
└─ data/                    # the CARE zip (git-ignored)
```

## Limitations & next steps

Few confirmed failures (a dozen), so numbers are indicative; the 14-day horizon is a deliberate
choice. Next: tune the alert threshold to maintenance cost, add vibration channels, and score
turbines continuously with periodic retraining.
