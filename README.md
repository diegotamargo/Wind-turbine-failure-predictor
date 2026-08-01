# Wind-Turbine Component Failure Prediction

**Predictive maintenance on real wind-farm SCADA data.** Given a turbine's sensor history, the
model answers a simple operational question for each critical component:

> **Will this component fail in the next *N* days?**

It is tackled **two complementary ways**, per component, for the four costliest subsystems —
**gearbox** (multiplicadora), **generator** (generador), **transformer** (transformador) and
**hydraulic group** (grupo hidráulico):

1. **Classification** — *"will it fail in the next N days?"* (evaluated with PR-AUC).
2. **Regression** — *"how many days until failure?"* (Remaining Useful Life, evaluated with
   cross-validated, out-of-sample **R²**).

The whole analysis lives in one notebook and uses only the standard data-science stack
(`pandas` + `scikit-learn`), so every step can be explained end to end.

---

## Why it matters

An unplanned gearbox failure means an unexpected stop, an emergency crane, and lost production.
Catching the early warning signs days in advance lets a team **schedule** the repair instead of
reacting to a breakdown. The cost is asymmetric — **missing a real failure (false negative) is far
worse than a false alarm (false positive)** — and the modelling choices reflect that.

---

## Approach at a glance

| Step | What we do | Why |
|------|-----------|-----|
| **Label** | Mark every reading in the *N* days before a confirmed failure as positive | Turns the failure log into a supervised target |
| **Features** | Rolling-window summaries (mean, std, min, max, **trend**) of each signal | A failure shows up as a *trend*, not a single reading |
| **Split** | Train on the **past**, test on the **future** (by date) | Avoids data leakage — the #1 mistake in time-series ML |
| **Models** | Logistic Regression (baseline) → Random Forest | Simple, transparent, and interpretable |
| **Metric** | **PR-AUC** for classification; cross-validated **R²** for the regression framing | Failures are rare (accuracy misleads); R² is the right score for a continuous days-to-failure target |
| **Validation** | `cross_val_score` averaged with `np.mean()`, folds **grouped by failure episode** (`GroupKFold`) | An honest out-of-sample estimate — each fold is tested on failures it never saw |
| **Explain** | `feature_importances_` and coefficients | The model should lean on the physically relevant sensors |

> **On vibration:** open SCADA datasets rarely include raw vibration, so we use **bearing and oil
> temperatures as condition indicators** — the standard industry proxy, since a failing bearing
> heats up before it breaks.

---

## Selected results *(demo data — illustrative)*

Early-warning readout — the predicted failure probability climbs and crosses the alert threshold
**days before** a real gearbox failure:

![Early warning](reports/figures/07_early_warning_GEARBOX.png)

Precision–Recall by component, and the sensors the gearbox model relies on:

![PR curves](reports/figures/04_pr_curves.png)
![Feature importances](reports/figures/06_importances_GEARBOX.png)

**Regression framing (Remaining Useful Life).** Predicting *days-to-failure* and scoring it with
cross-validated, out-of-sample R² (`GroupKFold` by failure episode) — the model counts down the
days to a gearbox failure it never saw in training:

![RUL predicted vs actual](reports/figures/08_rul_scatter_GEARBOX.png)

*(The figures above are produced from the synthetic demo data so the repo renders out of the box.
Re-run the notebook on the real EDP dataset for meaningful numbers — see below.)*

---

## Getting the data

The project targets the **[EDP Open Data](https://www.edp.com/en/innovation/data)** wind farm:
10-minute SCADA signals from 5 turbines (2016–2017) plus a **confirmed-failure log** labelled by
component.

You have two options.

### Option A — run immediately on demo data (no download)
Just run the notebook. If `data/raw/` is empty it auto-generates a small **synthetic** dataset
with the exact EDP schema (via `make_sample_data.py`) and prints a clear "demo mode" banner.
Great for a first look; the numbers are illustrative only.

### Option B — use the real EDP data
1. Download the EDP wind-turbine dataset (e.g. from Kaggle — search *"EDP wind turbine SCADA
   failures"*, or the EDP open-data page).
2. Drop the files into `data/raw/`. The loader auto-detects them, so you just need:
   - the **SCADA signal** files (the 2016 and 2017 turbine sensor files), and
   - the **failure log** (the file that contains a `Component` column with values like
     `GEARBOX`, `GENERATOR`, `TRANSFORMER`, `HYDRAULIC_GROUP`).
3. Re-run the notebook. It will use the real files automatically (no code changes needed).

---

## How to run

```bash
# 1. Create and activate a virtual environment (Python 3.12+; built on 3.14)
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Launch Jupyter and open the notebook
jupyter lab notebooks/wind_turbine_failure_prediction.ipynb
```

Then **Run All**. Everything is driven from the configuration cell (§2) — change `HORIZON_DAYS`,
`WINDOW_HOURS`, or `TRAIN_END` and re-run.

---

## Project structure

```
wind-turbine-failure-prediction/
├─ notebooks/
│  └─ wind_turbine_failure_prediction.ipynb   # the full analysis (start here)
├─ make_sample_data.py     # generates synthetic demo data with the EDP schema
├─ requirements.txt
├─ reports/figures/        # charts exported by the notebook
└─ data/raw/               # your EDP files (git-ignored)
```

---

## Limitations

- **Few confirmed failures** — a couple of dozen labelled events, so per-component results are
  evidence rather than precise figures.
- **Temperature as a vibration proxy** — real vibration channels would likely help.
- **One farm, two years** — patterns may not transfer to other turbine models or climates.

## Possible next steps

Add vibration data, calibrate probabilities to expected maintenance cost, and wrap the trained
model in a scheduled scoring job that retrains as new confirmed outcomes arrive.
