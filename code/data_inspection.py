"""
data_inspection.py
==================
Phase 1 — Dataset Inventory

Scans all CSV files in the raw data directory, extracts metadata from
each daily file, and produces a comprehensive dataset inventory table.

Usage (standalone):
    python code/data_inspection.py --config configuration/config.yaml

Output:
    results/tables/dataset_inventory.csv
"""

import os
import logging
import csv
import yaml
import argparse
from pathlib import Path

import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)


def load_config(config_path: str) -> dict:
    """Load YAML configuration file."""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def collect_csv_files(raw_data_dir: str, start_date: str = None, end_date: str = None) -> list:
    """
    Walk the monthly subdirectories and return a sorted list of CSV file paths
    whose filename dates fall within [start_date, end_date].

    Parameters
    ----------
    raw_data_dir : str
        Root directory containing monthly folders.
    start_date : str or None
        ISO date string 'YYYY-MM-DD'. If None, no lower bound.
    end_date : str or None
        ISO date string 'YYYY-MM-DD'. If None, no upper bound.

    Returns
    -------
    list of Path
        Sorted list of matching CSV file paths.
    """
    start = pd.Timestamp(start_date) if start_date else pd.Timestamp.min
    end   = pd.Timestamp(end_date)   if end_date   else pd.Timestamp.max

    csv_files = []
    root = Path(raw_data_dir)

    for month_dir in sorted(root.iterdir()):
        if not month_dir.is_dir():
            continue
        for csv_path in sorted(month_dir.glob("*.csv")):
            # Filename format: YYYYMMDD.csv
            stem = csv_path.stem
            try:
                file_date = pd.Timestamp(stem)
            except Exception:
                logger.warning("Cannot parse date from filename: %s — skipping.", csv_path.name)
                continue
            if start <= file_date <= end:
                csv_files.append(csv_path)

    logger.info("Found %d CSV files in date range [%s, %s].", len(csv_files), start_date, end_date)
    return csv_files


def inspect_single_file(csv_path: Path, col_map: dict) -> dict:
    """
    Load one daily CSV and extract metadata without loading redundant data.

    Returns a dict with inspection results.
    """
    record = {
        "filename":        csv_path.name,
        "date":            csv_path.stem,
        "file_size_bytes": csv_path.stat().st_size,
        "n_rows":          None,
        "n_columns":       None,
        "columns":         None,
        "time_start":      None,
        "time_end":        None,
        "sampling_s_median": None,
        "n_missing_timestamps": None,
        "n_duplicate_timestamps": None,
        "n_missing_p_bat": None,
        "n_missing_soc":   None,
        "p_bat_min_kw":    None,
        "p_bat_max_kw":    None,
        "p_pv_max_kw":     None,
        "soc_min_pct":     None,
        "soc_max_pct":     None,
        "ess_max_kwh":     None,
        "ess_ini_kwh":     None,
        "n_implausible_p_bat": None,
        "error":           None,
    }

    try:
        df = pd.read_csv(csv_path, low_memory=False)
        record["n_rows"]    = len(df)
        record["n_columns"] = len(df.columns)
        record["columns"]   = ";".join(df.columns.tolist())

        # --- Timestamps ---
        time_col = col_map.get("time", "TIME")
        if time_col in df.columns:
            df[time_col] = pd.to_datetime(df[time_col], errors="coerce")
            df = df.dropna(subset=[time_col])
            df = df.sort_values(time_col)
            record["time_start"] = str(df[time_col].iloc[0])
            record["time_end"]   = str(df[time_col].iloc[-1])
            diffs = df[time_col].diff().dt.total_seconds().dropna()
            record["sampling_s_median"] = round(float(diffs.median()), 1) if len(diffs) > 0 else None
            record["n_duplicate_timestamps"] = int(df[time_col].duplicated().sum())
            # Expected rows at 1-min resolution
            if len(df) > 1:
                expected = int((df[time_col].iloc[-1] - df[time_col].iloc[0]).total_seconds() / 60) + 1
                record["n_missing_timestamps"] = max(0, expected - len(df))

        # --- Battery power ---
        p_bat_col = col_map.get("p_bat", "P_BAT")
        if p_bat_col in df.columns:
            p_bat = pd.to_numeric(df[p_bat_col], errors="coerce")
            record["n_missing_p_bat"]     = int(p_bat.isna().sum())
            record["p_bat_min_kw"]        = round(float(p_bat.min()), 4) if p_bat.notna().any() else None
            record["p_bat_max_kw"]        = round(float(p_bat.max()), 4) if p_bat.notna().any() else None
            # Implausible: |P_BAT| > 50 kW (10× nominal capacity is unrealistic)
            record["n_implausible_p_bat"] = int((p_bat.abs() > 50).sum())

        # --- PV power ---
        p_pv_col = col_map.get("p_pv", "P_PV")
        if p_pv_col in df.columns:
            p_pv = pd.to_numeric(df[p_pv_col], errors="coerce")
            record["p_pv_max_kw"] = round(float(p_pv.max()), 4) if p_pv.notna().any() else None

        # --- SOC ---
        soc_col = col_map.get("soc_real", "SOC_REAL")
        if soc_col in df.columns:
            soc = pd.to_numeric(df[soc_col], errors="coerce")
            record["n_missing_soc"] = int(soc.isna().sum())
            record["soc_min_pct"]   = round(float(soc.min()), 4) if soc.notna().any() else None
            record["soc_max_pct"]   = round(float(soc.max()), 4) if soc.notna().any() else None

        # --- Capacity & Initial State ---
        ess_max_col = col_map.get("ess_max", "ESS_MAX")
        ess_ini_col = col_map.get("ess_ini", "ESS_INI")
        if ess_max_col in df.columns:
            val = pd.to_numeric(df[ess_max_col], errors="coerce").dropna()
            record["ess_max_kwh"] = round(float(val.iloc[0]), 4) if len(val) > 0 else None
        if ess_ini_col in df.columns:
            val = pd.to_numeric(df[ess_ini_col], errors="coerce").dropna()
            record["ess_ini_kwh"] = round(float(val.iloc[0]), 4) if len(val) > 0 else None

    except Exception as exc:
        record["error"] = str(exc)
        logger.error("Error inspecting %s: %s", csv_path.name, exc)

    return record


def run_inspection(config: dict) -> pd.DataFrame:
    """
    Run the full dataset inspection and return the inventory DataFrame.

    Parameters
    ----------
    config : dict
        Loaded YAML configuration.

    Returns
    -------
    pd.DataFrame
        One row per CSV file with metadata.
    """
    raw_dir    = config["data"]["raw_data_dir"]
    start_date = config["data"].get("start_date")
    end_date   = config["data"].get("end_date")
    col_map    = config["columns"]
    out_dir    = Path(config["output"]["tables_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_files = collect_csv_files(raw_dir, start_date, end_date)

    records = []
    for i, csv_path in enumerate(csv_files):
        if i % 30 == 0:
            logger.info("Inspecting file %d/%d: %s", i + 1, len(csv_files), csv_path.name)
        records.append(inspect_single_file(csv_path, col_map))

    inventory = pd.DataFrame(records)

    # Summary statistics
    logger.info("\n=== DATASET INVENTORY SUMMARY ===")
    logger.info("Total files : %d", len(inventory))
    logger.info("Total rows  : %d", inventory["n_rows"].sum())
    logger.info("Date range  : %s → %s",
                inventory["date"].min(), inventory["date"].max())
    logger.info("Median sampling (s) : %.1f", inventory["sampling_s_median"].median())
    logger.info("Files with missing timestamps : %d",
                (inventory["n_missing_timestamps"] > 0).sum())
    logger.info("Files with duplicate timestamps : %d",
                (inventory["n_duplicate_timestamps"] > 0).sum())
    logger.info("P_BAT range (kW) : [%.4f, %.4f]",
                inventory["p_bat_min_kw"].min(), inventory["p_bat_max_kw"].max())
    logger.info("SOC range (%%) : [%.4f, %.4f]",
                inventory["soc_min_pct"].min(), inventory["soc_max_pct"].max())

    # Save
    out_path = out_dir / "dataset_inventory.csv"
    inventory.to_csv(out_path, index=False)
    logger.info("Dataset inventory saved → %s", out_path)

    return inventory


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="BESS Dataset Inspection")
    parser.add_argument("--config", default="configuration/config.yaml")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    cfg = load_config(args.config)
    run_inspection(cfg)
