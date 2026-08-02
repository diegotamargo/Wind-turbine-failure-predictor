"""
Preprocess the CARE To Compare dataset into compact per-farm feature tables.

The raw dataset is large (~17 GB for Wind Farm C alone), so we do the heavy ETL here,
once, and write small Parquet files that the notebook can load in seconds.

For each wind farm (A, B, C) this script:
  1. Reads every event CSV straight from the zip (no need to unzip 17 GB to disk).
  2. Keeps only the reliable 10-minute AVERAGE channels (``*_avg``); the Min/Max/Std
     channels have documented quality issues.
  3. Downsamples to ~hourly and builds rolling-window features (level, variability, trend).
  4. Labels each row by horizon: positive (1) if a confirmed failure follows within
     HORIZON_DAYS (the run-up before the outage), else 0.
  5. Keeps only rows where the turbine is still operating (status 0/1/2 = normal/derated/
     idling) so the model learns to spot a failure brewing while running, not to recognise
     obvious downtime (status 3/4 = service/fault are excluded).
  6. Writes data/processed/<farm>_features.parquet plus small metadata CSVs.

Usage:
    python build_features.py A          # one farm
    python build_features.py A B C      # several
    python build_features.py            # all three
"""

from __future__ import annotations

import gc
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parent
ZIP_PATH = next((ROOT / "data").glob("*.zip"))
OUT_DIR = ROOT / "data" / "processed"
OUT_DIR.mkdir(parents=True, exist_ok=True)

FARMS = {"A": "Wind Farm A", "B": "Wind Farm B", "C": "Wind Farm C"}

META_COLS = ["time_stamp", "asset_id", "id", "train_test", "status_type_id"]
NORMAL_STATUS = {0, 1, 2}       # turbine still operating (normal / derated / idling)
DOWNSAMPLE = 6                   # keep every 6th 10-min row -> ~hourly
WINDOW = 24                      # rolling window length (in ~hours)
HORIZON_DAYS = 14                # a row is positive if a failure follows within this many days
STEPS_PER_DAY = 144             # 10-minute rows per day (before downsampling)
NEG_CAP = 200_000                # cap on negative rows per farm (majority-class downsampling)
RNG = np.random.default_rng(0)


def read_event_info(zf: zipfile.ZipFile, folder: str) -> pd.DataFrame:
    with zf.open(f"CARE_To_Compare/{folder}/event_info.csv") as fh:
        ev = pd.read_csv(fh, sep=";")
    ev.columns = [c.strip().lower() for c in ev.columns]
    asset_col = "asset_id" if "asset_id" in ev.columns else "asset"
    ev = ev.rename(columns={asset_col: "asset_id"})
    return ev


def read_feature_description(zf: zipfile.ZipFile, folder: str) -> dict[str, str]:
    # Maps the anonymised sensor base name -> human description (Farm A is fully described).
    name = f"CARE_To_Compare/{folder}/feature_description.csv"
    try:
        with zf.open(name) as fh:
            fd = pd.read_csv(fh, sep=";", encoding="latin-1")
    except KeyError:
        return {}
    fd.columns = [c.strip().lower() for c in fd.columns]
    return dict(zip(fd["sensor_name"], fd["description"]))


def build_file(df: pd.DataFrame, avg_cols: list[str], eid: int,
               label: str, start_id: float, end_id: float) -> pd.DataFrame | None:
    df = df.sort_values("id")
    # Baseline = this turbine's own normal level for each sensor, from its ~1-year
    # training history. Deviations from it transfer across turbines and conditions.
    train = df.loc[df["train_test"] == "train", avg_cols]
    train = train if len(train) else df[avg_cols]
    baseline = train.median()
    base_std = train.std().replace(0, np.nan)            # spread of each sensor when healthy

    ds = df.iloc[::DOWNSAMPLE].reset_index(drop=True)   # ~hourly
    if len(ds) <= WINDOW + 2:
        return None

    block = ds[avg_cols]
    roll = block.rolling(WINDOW, min_periods=WINDOW // 2)
    roll_mean = roll.mean()
    out = pd.concat([
        block.add_suffix("_now"),                              # absolute level
        ((block - baseline) / base_std).add_suffix("_z"),     # sigmas above own normal
        ((roll_mean - baseline) / base_std).add_suffix("_zmean"),  # smoothed z-score
        roll.std().add_suffix("_std"),                         # variability
        (block - block.shift(WINDOW)).add_suffix("_trend"),   # short-term change
    ], axis=1).astype("float32")

    # Label = the HORIZON_DAYS run-up BEFORE the failure (while still operating).
    # CARE's event window is the downtime itself; the degradation shows up in the
    # operating rows just before it, so that run-up is what we want to predict.
    if label == "anomaly":
        lo = start_id - HORIZON_DAYS * STEPS_PER_DAY
        y = ((ds["id"] >= lo) & (ds["id"] < start_id)).to_numpy()
    else:
        y = np.zeros(len(ds), dtype=bool)
    out["y"] = y.astype("int8")
    out["event_id"] = np.int32(eid)
    out["asset_id"] = ds["asset_id"].to_numpy()
    out["id"] = ds["id"].to_numpy()   # row order within the event (for time-series plots)
    out["_anom"] = np.int8(1 if label == "anomaly" else 0)

    # Keep operating rows (status 0/1/2) and drop the rolling-window warm-up rows.
    # Fill the remaining gaps with 0: a NaN z-score comes from a constant ("dead") sensor,
    # for which "0 deviation from normal" is the right value. Row-wise dropna would be wrong
    # here because one all-NaN column (a dead sensor) would delete every row.
    warmup = np.arange(len(ds)) < WINDOW
    keep = ds["status_type_id"].isin(NORMAL_STATUS).to_numpy() & (~warmup)
    out = out[keep].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    return out


def process_farm(farm: str) -> None:
    folder = FARMS[farm]
    print(f"\n=== Wind Farm {farm} ===")
    with zipfile.ZipFile(ZIP_PATH) as zf:
        ev = read_event_info(zf, folder)
        desc = read_feature_description(zf, folder)
        names = zf.namelist()
        files = sorted(
            [n for n in names if n.startswith(f"CARE_To_Compare/{folder}/datasets/") and n.endswith(".csv")],
            key=lambda n: int(Path(n).stem),
        )

        ev_by_id = ev.set_index("event_id")
        parts = []
        for i, name in enumerate(files, 1):
            eid = int(Path(name).stem)
            if eid not in ev_by_id.index:
                continue
            row = ev_by_id.loc[eid]

            # Read only the columns we need (meta + average channels).
            with zf.open(name) as fh:
                header = pd.read_csv(fh, sep=";", nrows=0).columns.tolist()
            avg_cols = [c for c in header if c.endswith("_avg")]
            usecols = META_COLS + avg_cols
            with zf.open(name) as fh:
                df = pd.read_csv(fh, sep=";", usecols=usecols)

            part = build_file(df, avg_cols, eid, str(row["event_label"]),
                              float(row["event_start_id"]), float(row["event_end_id"]))
            if part is not None:
                parts.append(part)
            print(f"  [{i}/{len(files)}] event {eid:>3} ({row['event_label']}) "
                  f"-> {0 if part is None else len(part):>6} rows", flush=True)
            del df
            gc.collect()

    data = pd.concat(parts, ignore_index=True)
    del parts
    gc.collect()

    # Downsample only the pure-normal datasets (bulk negatives). Rows from anomaly
    # datasets are all kept, so each failure's full timeline stays intact for plotting
    # and the model still sees each turbine's own baseline as hard negatives.
    anom = data[data["_anom"] == 1]
    norm = data[data["_anom"] == 0]
    if len(norm) > NEG_CAP:
        norm = norm.iloc[RNG.choice(len(norm), NEG_CAP, replace=False)]
    data = pd.concat([anom, norm], ignore_index=True).drop(columns="_anom")

    out_path = OUT_DIR / f"{farm}_features.parquet"
    data.to_parquet(out_path, index=False)

    # Save event metadata (label + root cause) and the sensor-name map.
    ev.to_csv(OUT_DIR / f"{farm}_events.csv", index=False)
    if desc:
        pd.Series(desc, name="description").rename_axis("sensor_name") \
          .to_csv(OUT_DIR / f"{farm}_sensor_names.csv")

    print(f"  saved {out_path.name}: {len(data):,} rows, "
          f"{data.shape[1]-3} features, positives={int((data['y']==1).sum()):,}")


def main() -> None:
    farms = [a.upper() for a in sys.argv[1:]] or list(FARMS)
    print("Zip:", ZIP_PATH.name)
    for farm in farms:
        process_farm(farm)


if __name__ == "__main__":
    main()
