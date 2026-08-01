"""
DEMO data generator that mimics the schema of the EDP Open Data wind-farm dataset.

Why does this exist?
--------------------
The notebook is built for the REAL EDP data (which you download from Kaggle and drop
into `data/raw/`). But so the project can run end-to-end WITHOUT having downloaded
anything yet (e.g. when a recruiter clones the repo), this script writes small
synthetic CSVs with exactly the same column and file names as EDP.

IMPORTANT: this data is SIMULATED. Results are only meaningful with the real dataset.
The notebook prints a clear warning whenever it is running on demo data.

Usage:
    python make_sample_data.py           # writes the demo CSVs into data/raw/
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

# Reproducibility: same seed -> same data every time.
RNG = np.random.default_rng(42)

RAW_DIR = Path(__file__).parent / "data" / "raw"

# The 5 turbines of the EDP wind farm.
TURBINES = ["T01", "T06", "T07", "T09", "T11"]

# Period (same as EDP: 2016-2017). We use an hourly frequency in the demo to keep the
# file small; the real dataset is 10-minute and the notebook handles it the same way.
START = pd.Timestamp("2016-01-01 00:00:00")
END = pd.Timestamp("2017-12-31 23:00:00")

# Calendar of confirmed failures (turbine, component, date).
# Spread across 2016 and 2017 so failures appear in both the train and the test split.
# The component names are the same ones used by the EDP failure log.
FAILURES = [
    # Gearbox
    ("T01", "GEARBOX", "2016-07-12 09:00:00"),
    ("T06", "GEARBOX", "2016-12-05 03:00:00"),
    ("T11", "GEARBOX", "2017-08-27 12:00:00"),
    ("T01", "GEARBOX", "2017-09-03 14:00:00"),
    # Generator (includes the generator-bearing label)
    ("T06", "GENERATOR", "2016-10-05 11:00:00"),
    ("T11", "GENERATOR_BEARING", "2017-03-11 13:00:00"),
    ("T06", "GENERATOR", "2017-06-20 08:00:00"),
    ("T09", "GENERATOR", "2017-10-10 06:00:00"),
    # Transformer
    ("T07", "TRANSFORMER", "2016-05-18 16:00:00"),
    ("T01", "TRANSFORMER", "2016-09-15 22:00:00"),
    ("T09", "TRANSFORMER", "2017-05-02 09:00:00"),
    ("T07", "TRANSFORMER", "2017-11-09 10:00:00"),
    # Hydraulic group
    ("T09", "HYDRAULIC_GROUP", "2016-08-22 07:00:00"),
    ("T11", "HYDRAULIC_GROUP", "2016-11-20 15:00:00"),
    ("T09", "HYDRAULIC_GROUP", "2017-04-14 19:00:00"),
    ("T07", "HYDRAULIC_GROUP", "2017-07-08 05:00:00"),
]

# Which temperature signal slowly degrades (rises) in the days before each failure type.
# This is the "physical mechanism" the model will learn to detect.
DEGRADATION_SIGNAL = {
    "GEARBOX": "Gear_Bear_Temp_Avg",
    "GENERATOR": "Gen_Phase1_Temp_Avg",
    "GENERATOR_BEARING": "Gen_Bear_Temp_Avg",
    "TRANSFORMER": "HVTrafo_Phase1_Temp_Avg",
    "HYDRAULIC_GROUP": "Hyd_Oil_Temp_Avg",
}

DEGRADATION_DAYS = 21  # how many days before the failure the temperature starts rising


def power_curve(wind: np.ndarray) -> np.ndarray:
    """Simplified power curve of a ~2 MW wind turbine.

    - Below 3 m/s (cut-in) it produces nothing.
    - Between 3 and 12 m/s power ramps up to rated (2000 kW).
    - Between 12 and 25 m/s it stays at rated.
    - Above 25 m/s (cut-out) it shuts down for safety.
    """
    p = np.zeros_like(wind)
    ramp = (wind >= 3) & (wind < 12)
    p[ramp] = 2000.0 * ((wind[ramp] - 3) / (12 - 3)) ** 3
    p[(wind >= 12) & (wind <= 25)] = 2000.0
    return p


def build_turbine(turbine: str, index: pd.DatetimeIndex) -> pd.DataFrame:
    """Generate the SCADA signals of one turbine for the whole period."""
    n = len(index)
    hours = (index - index[0]).total_seconds().to_numpy() / 3600.0
    day_of_year = index.dayofyear.to_numpy()

    # Wind: seasonal (windier in winter) + daily cycle + noise. Never negative.
    seasonal = 7 + 3 * np.cos(2 * np.pi * (day_of_year - 15) / 365)
    diurnal = 1.5 * np.sin(2 * np.pi * hours / 24)
    wind = seasonal + diurnal + RNG.normal(0, 2.0, n)
    wind = np.clip(wind, 0, 28)

    # Power derived from wind (with some measurement noise).
    power = power_curve(wind) + RNG.normal(0, 30, n)
    power = np.clip(power, 0, 2100)

    # Rotation speed proportional to wind (saturates at rated).
    rotor_rpm = np.clip(wind * 1.4, 0, 16) + RNG.normal(0, 0.3, n)
    gen_rpm = rotor_rpm * 100 + RNG.normal(0, 20, n)

    # Ambient temperature: seasonal + daily cycle.
    amb_temp = 12 + 8 * np.cos(2 * np.pi * (day_of_year - 200) / 365) \
        + 4 * np.sin(2 * np.pi * hours / 24) + RNG.normal(0, 1.5, n)

    # Component temperatures rise with load (power) and with ambient temperature.
    # Each one has its own base level and noise.
    load = power / 2000.0

    def comp_temp(base: float, load_gain: float, noise: float) -> np.ndarray:
        return base + load_gain * load + 0.5 * amb_temp + RNG.normal(0, noise, n)

    df = pd.DataFrame({
        "Timestamp": index,
        "Turbine_ID": turbine,
        "Amb_WindSpeed_Avg": wind,
        "Amb_WindDir_Abs_Avg": RNG.uniform(0, 360, n),
        "Amb_Temp_Avg": amb_temp,
        "Grd_Prod_Pwr_Avg": power,
        "Rtr_RPM_Avg": rotor_rpm,
        "Gen_RPM_Avg": gen_rpm,
        "Gen_Bear_Temp_Avg": comp_temp(45, 25, 2.0),
        "Gen_Phase1_Temp_Avg": comp_temp(60, 40, 2.5),
        "Gen_Phase2_Temp_Avg": comp_temp(60, 40, 2.5),
        "Gen_Phase3_Temp_Avg": comp_temp(60, 40, 2.5),
        "Gear_Oil_Temp_Avg": comp_temp(50, 20, 1.5),
        "Gear_Bear_Temp_Avg": comp_temp(55, 22, 2.0),
        "Hyd_Oil_Temp_Avg": comp_temp(40, 15, 1.5),
        "HVTrafo_Phase1_Temp_Avg": comp_temp(65, 30, 2.0),
        "HVTrafo_Phase2_Temp_Avg": comp_temp(65, 30, 2.0),
        "HVTrafo_Phase3_Temp_Avg": comp_temp(65, 30, 2.0),
        "Nac_Temp_Avg": comp_temp(20, 5, 1.0),
        "Blds_PitchAngle_Avg": np.where(wind > 12, (wind - 12) * 2, 0) + RNG.normal(0, 0.5, n),
    })
    return df


def inject_degradation(df: pd.DataFrame, turbine: str) -> pd.DataFrame:
    """Add a progressive temperature rise in the days leading up to each failure."""
    ts = df["Timestamp"]
    for t_id, component, when in FAILURES:
        if t_id != turbine:
            continue
        fail_time = pd.Timestamp(when)
        signal = DEGRADATION_SIGNAL[component]
        start = fail_time - pd.Timedelta(days=DEGRADATION_DAYS)
        mask = (ts >= start) & (ts <= fail_time)
        if mask.any():
            # Ramp from 0 to 1 from the start of degradation up to the failure.
            progress = (ts[mask] - start) / (fail_time - start)
            # Temperature rises by up to +18 degrees, accelerating near the end.
            df.loc[mask, signal] += 18.0 * (progress ** 2)
    return df


def main() -> None:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    index = pd.date_range(START, END, freq="h")

    frames = []
    for turbine in TURBINES:
        df = build_turbine(turbine, index)
        df = inject_degradation(df, turbine)
        frames.append(df)
    scada = pd.concat(frames, ignore_index=True)

    # Simulate a few data gaps (as in real life).
    gap = RNG.random(len(scada)) < 0.01
    scada.loc[gap, "Grd_Prod_Pwr_Avg"] = np.nan

    # Round so the CSVs are smaller.
    num_cols = scada.select_dtypes("number").columns
    scada[num_cols] = scada[num_cols].round(2)

    # Save the signals into two files (2016 and 2017), like EDP does.
    for year in (2016, 2017):
        part = scada[scada["Timestamp"].dt.year == year]
        out = RAW_DIR / f"wind-turbine-scada-signals-{year}_DEMO.csv"
        part.to_csv(out, index=False)
        print(f"  wrote {out.name}: {len(part):,} rows")

    # Confirmed-failure log: same columns as EDP.
    failures = pd.DataFrame(
        [(t, pd.Timestamp(w), c, "Component replaced (DEMO)") for t, c, w in FAILURES],
        columns=["Turbine_ID", "Timestamp", "Component", "Remarks"],
    )
    out = RAW_DIR / "opendata-wind-turbine-failures_DEMO.csv"
    failures.to_csv(out, index=False)
    print(f"  wrote {out.name}: {len(failures)} failures")
    print("\nDEMO data generated. Remember: it is synthetic; replace it with the real EDP data.")


if __name__ == "__main__":
    main()
