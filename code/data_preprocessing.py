"""
data_preprocessing.py
=====================
Phase 4 — Data Preprocessing Pipeline

Loads all daily CSV files for the configured period, concatenates them,
cleans the data, verifies physical plausibility, and saves a standardised
processed dataset. Never modifies the original source files.

Usage (standalone):
    python code/data_preprocessing.py --config configuration/config.yaml

Outputs:
    data/processed/bess_full_dataset.csv   — cleaned merged dataset
    results/tables/data_quality_report.csv — quality metrics per day
"""

import logging
import argparse
from pathlib import Path

import pandas as pd
import numpy as np
import yaml

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_and_merge_files(csv_files: list, col_map: dict) -> pd.DataFrame:
    """
    Load all daily CSV files and concatenate them into a single DataFrame.

    Parameters
    ----------
    csv_files : list of Path
    col_map   : dict mapping generic names to actual column names

    Returns
    -------
    pd.DataFrame  (unsorted, uncleaned)
    """
    frames = []
    time_col = col_map["time"]

    for csv_path in csv_files:
        try:
            df = pd.read_csv(csv_path, low_memory=False)
            df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
            frames.append(df)
        except Exception as exc:
            logger.error("Failed to load %s: %s", csv_path.name, exc)

    if not frames:
        raise RuntimeError("No CSV files could be loaded.")

    merged = pd.concat(frames, ignore_index=True)
    logger.info("Merged %d files → %d raw rows.", len(frames), len(merged))
    return merged


def clean_dataset(df: pd.DataFrame, col_map: dict, config: dict) -> tuple:
    """
    Clean the merged DataFrame and produce a quality report.

    Steps:
      1. Parse and sort timestamps
      2. Remove duplicate timestamps (keep first)
      3. Convert numeric columns
      4. Identify and flag implausible power values
      5. Forward-fill per-day metadata columns (ESS_MAX, ESS_INI)
      6. Verify SOC range [0, 100]
      7. Report missing values

    Returns
    -------
    df_clean : pd.DataFrame
    quality_report : pd.DataFrame
    """
    time_col    = col_map["time"]
    p_bat_col   = col_map["p_bat"]
    p_pv_col    = col_map["p_pv"]
    load_col    = col_map["load"]
    p_grid_col  = col_map["p_grid"]
    soc_col     = col_map["soc_real"]
    ess_max_col = col_map["ess_max"]
    ess_ini_col = col_map["ess_ini"]
    delta_col   = col_map["delta_ess"]
    p_bat_kwh   = col_map["p_bat_kwh"]

    report_rows = []

    # 1. Sort by time
    df = df.sort_values(time_col).reset_index(drop=True)

    # 2. Remove duplicate timestamps
    n_before = len(df)
    df = df.drop_duplicates(subset=[time_col], keep="first")
    n_dupes = n_before - len(df)
    logger.info("Removed %d duplicate timestamps.", n_dupes)

    # 3. Drop rows where timestamp is NaT
    df = df.dropna(subset=[time_col]).reset_index(drop=True)

    # 4. Numeric conversion for core columns
    numeric_cols = [p_bat_col, p_pv_col, load_col, p_grid_col, soc_col,
                    delta_col, p_bat_kwh, ess_max_col, ess_ini_col]
    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # 5. Forward-fill per-day metadata (ESS_MAX, ESS_INI only appear in first row)
    #    Group by day, then broadcast first valid value within each day
    df["_date"] = df[time_col].dt.date
    for meta_col in [ess_max_col, ess_ini_col]:
        if meta_col in df.columns:
            df[meta_col] = df.groupby("_date")[meta_col].transform(
                lambda x: x.iloc[0] if x.notna().any() else np.nan
            )
    df = df.drop(columns=["_date"])

    # 6. Flag implausible battery power (|P_BAT| > 100 kW is physically impossible
    #    for a ~30 kWh/C-rate system; use 50 kW as threshold)
    if p_bat_col in df.columns:
        implausible_mask = df[p_bat_col].abs() > 50
        n_impl = implausible_mask.sum()
        if n_impl > 0:
            logger.warning("Found %d implausible P_BAT values (|P| > 50 kW). Setting to NaN.", n_impl)
            df.loc[implausible_mask, p_bat_col] = np.nan

    # 7. Flag implausible SOC [0, 100]
    if soc_col in df.columns:
        soc_bad = (df[soc_col] < 0) | (df[soc_col] > 100)
        n_soc_bad = soc_bad.sum()
        if n_soc_bad > 0:
            logger.warning("Found %d SOC values outside [0, 100]%%.", n_soc_bad)

    # 8. Per-day quality report
    df["_date"] = df[time_col].dt.date
    for date_val, group in df.groupby("_date"):
        row = {
            "date":                 str(date_val),
            "n_rows":               len(group),
            "n_missing_p_bat":      group[p_bat_col].isna().sum() if p_bat_col in group else None,
            "n_missing_soc":        group[soc_col].isna().sum()   if soc_col   in group else None,
            "p_bat_min_kw":         group[p_bat_col].min()        if p_bat_col in group else None,
            "p_bat_max_kw":         group[p_bat_col].max()        if p_bat_col in group else None,
            "p_pv_max_kw":          group[p_pv_col].max()         if p_pv_col  in group else None,
            "soc_start_pct":        group[soc_col].iloc[0]        if soc_col   in group else None,
            "soc_end_pct":          group[soc_col].iloc[-1]       if soc_col   in group else None,
            "ess_max_kwh":          group[ess_max_col].iloc[0]    if ess_max_col in group else None,
            "ess_ini_kwh":          group[ess_ini_col].iloc[0]    if ess_ini_col in group else None,
            "time_gap_seconds_max": (group[time_col].diff().dt.total_seconds().max()
                                     if len(group) > 1 else None),
        }
        report_rows.append(row)

    df = df.drop(columns=["_date"])
    quality_report = pd.DataFrame(report_rows)

    logger.info("Clean dataset: %d rows, %d columns.", len(df), len(df.columns))
    missing_summary = df[numeric_cols].isna().sum()
    logger.info("Missing values per column:\n%s", missing_summary[missing_summary > 0].to_string())

    return df, quality_report


def verify_power_convention(df: pd.DataFrame, col_map: dict, convention: str) -> None:
    """
    Log a verification of the power sign convention against SOC trajectory.

    For 'negative_charge': when P_BAT < 0, SOC should decrease (battery charging means
    energy flowing IN from grid/PV — but wait, let's think:
      - charging: external power flows INTO battery → SOC increases
      - discharging: power flows OUT of battery → SOC decreases

    With negative_charge convention:
      - P_BAT < 0 → charging → SOC should INCREASE
      - P_BAT > 0 → discharging → SOC should DECREASE
    We verify this correlation from the data.
    """
    p_bat_col = col_map["p_bat"]
    soc_col   = col_map["soc_real"]
    time_col  = col_map["time"]

    if p_bat_col not in df.columns or soc_col not in df.columns:
        return

    sub = df[[time_col, p_bat_col, soc_col]].dropna()
    if len(sub) < 2:
        return

    delta_soc = sub[soc_col].diff()
    p_bat     = sub[p_bat_col]

    # When P_BAT < 0 (charging), delta_SOC should be positive (or near zero at night standby)
    charging_mask    = p_bat < -0.05
    discharging_mask = p_bat >  0.05

    if charging_mask.sum() > 10:
        mean_dsoc_charging = delta_soc[charging_mask].mean()
        logger.info("Convention check | P_BAT<0 (charging): mean ΔSOC = %.4f%% (expect > 0)", mean_dsoc_charging)
    if discharging_mask.sum() > 10:
        mean_dsoc_discharging = delta_soc[discharging_mask].mean()
        logger.info("Convention check | P_BAT>0 (discharging): mean ΔSOC = %.4f%% (expect < 0)", mean_dsoc_discharging)


def run_preprocessing(config: dict, csv_files: list = None) -> tuple:
    """
    Full preprocessing pipeline.

    Parameters
    ----------
    config    : dict  — loaded YAML config
    csv_files : list of Path (optional) — if None, determined from config

    Returns
    -------
    df_clean       : pd.DataFrame
    quality_report : pd.DataFrame
    """
    from data_inspection import collect_csv_files

    raw_dir    = config["data"]["raw_data_dir"]
    start_date = config["data"].get("start_date")
    end_date   = config["data"].get("end_date")
    col_map    = config["columns"]
    convention = config.get("power_convention", "negative_charge")
    out_dir    = Path(config["output"]["tables_dir"])
    proc_dir   = Path(config["data"]["processed_dir"])
    proc_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    if csv_files is None:
        csv_files = collect_csv_files(raw_dir, start_date, end_date)

    logger.info("Loading %d CSV files...", len(csv_files))
    df_raw = load_and_merge_files(csv_files, col_map)

    logger.info("Cleaning dataset...")
    df_clean, quality_report = clean_dataset(df_raw, col_map, config)

    logger.info("Verifying power sign convention...")
    verify_power_convention(df_clean, col_map, convention)

    # Save processed dataset
    out_csv = proc_dir / "bess_full_dataset.csv"
    df_clean.to_csv(out_csv, index=False)
    logger.info("Clean dataset saved → %s", out_csv)

    # Save quality report
    qr_path = out_dir / "data_quality_report.csv"
    quality_report.to_csv(qr_path, index=False)
    logger.info("Quality report saved → %s", qr_path)

    return df_clean, quality_report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BESS Data Preprocessing")
    parser.add_argument("--config", default="configuration/config.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    cfg = load_config(args.config)
    run_preprocessing(cfg)
