"""
main.py
=======
BESS Numerical Methods Project — Main Orchestrator

Runs the complete analysis pipeline in order:
  Phase 1: Dataset Inspection
  Phase 2: Data Preprocessing
  Phase 3: Interpolation Experiment
  Phase 4: Integration Experiment
  Phase 5: SOC Calculation
  Phase 6: Figure Generation
  Phase 7: Table & Excel Export

Usage:
    python code/main.py --config configuration/config.yaml

All outputs are written to the results/ directory.
Original dataset files are NEVER modified.
"""

import sys
import os
import argparse
import logging
import time
from pathlib import Path

# Ensure code/ is on the Python path when running from project root
sys.path.insert(0, str(Path(__file__).parent))

import yaml
import pandas as pd
import numpy as np

from data_inspection    import load_config, run_inspection, collect_csv_files
from data_preprocessing import run_preprocessing
from interpolation      import run_interpolation_experiment
from integration        import run_integration_experiment
from soc_calculation    import run_soc_calculation
from plotting           import generate_all_figures
from validation         import save_all_tables


def setup_logging(config: dict) -> None:
    """Configure root logger with file + console handlers."""
    log_level = getattr(logging, config["logging"].get("level", "INFO"))
    log_file  = Path(config["logging"]["log_file"])
    log_file.parent.mkdir(parents=True, exist_ok=True)

    fmt = "%(asctime)s [%(levelname)s] %(name)s: %(message)s"
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(str(log_file), mode="w", encoding="utf-8"),
    ]
    logging.basicConfig(level=log_level, format=fmt, handlers=handlers)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="BESS Numerical Methods Project — Full Pipeline"
    )
    parser.add_argument(
        "--config", default="configuration/config.yaml",
        help="Path to YAML configuration file."
    )
    args = parser.parse_args()

    # ----- Load configuration -----
    config  = load_config(args.config)
    setup_logging(config)
    logger  = logging.getLogger(__name__)
    col_map = config["columns"]

    t_global_start = time.perf_counter()
    logger.info("=" * 70)
    logger.info("BESS Numerical Methods Project — Pipeline Start")
    logger.info("=" * 70)
    logger.info("Configuration: %s", args.config)

    # ----- Phase 1: Dataset Inspection -----
    logger.info("\n--- PHASE 1: Dataset Inspection ---")
    inventory_df = run_inspection(config)

    # ----- Phase 2: Data Preprocessing -----
    logger.info("\n--- PHASE 2: Data Preprocessing ---")
    # Check if processed file already exists (skip re-merging if unchanged)
    proc_path = Path(config["data"]["processed_dir"]) / "bess_full_dataset.csv"
    if proc_path.exists():
        logger.info("Processed dataset found at %s — loading directly.", proc_path)
        df_clean = pd.read_csv(proc_path, parse_dates=[col_map["time"]], low_memory=False)
        # Load quality report
        qr_path = Path(config["output"]["tables_dir"]) / "data_quality_report.csv"
        quality_df = pd.read_csv(qr_path) if qr_path.exists() else pd.DataFrame()
    else:
        df_clean, quality_df = run_preprocessing(config)

    logger.info("Working dataset: %d rows, %d columns.", len(df_clean), len(df_clean.columns))

    # Ensure datetime type
    time_col = col_map["time"]
    if not pd.api.types.is_datetime64_any_dtype(df_clean[time_col]):
        df_clean[time_col] = pd.to_datetime(df_clean[time_col])

    # ----- Phase 3: Interpolation Experiment -----
    logger.info("\n--- PHASE 3: Interpolation Experiment ---")
    t0 = time.perf_counter()
    interp_results, interp_data = run_interpolation_experiment(df_clean, col_map, config)
    logger.info("Interpolation experiment complete (%.1f s).", time.perf_counter() - t0)

    # ----- Phase 4: Integration Experiment -----
    logger.info("\n--- PHASE 4: Integration Experiment ---")
    t0 = time.perf_counter()
    integr_results, cumul_data = run_integration_experiment(df_clean, col_map, config)
    logger.info("Integration experiment complete (%.1f s).", time.perf_counter() - t0)

    # ----- Phase 5: SOC Calculation -----
    logger.info("\n--- PHASE 5: SOC Calculation ---")
    t0 = time.perf_counter()
    soc_df, soc_metrics = run_soc_calculation(df_clean, col_map, config)
    logger.info("SOC calculation complete (%.1f s).", time.perf_counter() - t0)

    # ----- Phase 6: Figure Generation -----
    logger.info("\n--- PHASE 6: Figure Generation ---")
    t0 = time.perf_counter()
    generate_all_figures(
        df=df_clean,
        col_map=col_map,
        config=config,
        interp_data=interp_data,
        interp_results=interp_results,
        integr_results=integr_results,
        cumul_data=cumul_data,
        soc_df=soc_df,
    )
    logger.info("Figures complete (%.1f s).", time.perf_counter() - t0)

    # ----- Phase 7: Table & Excel Export -----
    logger.info("\n--- PHASE 7: Table & Excel Export ---")
    tables_dir = Path(config["output"]["tables_dir"])
    save_all_tables(
        inventory_df    = inventory_df,
        quality_df      = quality_df,
        interp_results  = interp_results,
        integr_results  = integr_results,
        soc_df          = soc_df,
        soc_metrics_df  = soc_metrics,
        out_dir         = tables_dir,
    )
    # Also save interpolation and SOC detail tables
    soc_df.to_csv(tables_dir / "soc_time_series.csv", index=False, float_format="%.6f")
    interp_results.to_csv(tables_dir / "interpolation_error_metrics.csv", index=False)
    integr_results.to_csv(tables_dir / "integration_energy_comparison.csv", index=False)
    soc_metrics.to_csv(tables_dir / "soc_error_metrics.csv", index=False)

    total_time = time.perf_counter() - t_global_start
    logger.info("\n" + "=" * 70)
    logger.info("Pipeline completed successfully in %.1f seconds.", total_time)
    logger.info("=" * 70)
    logger.info("\nOutputs:")
    logger.info("  Figures  → %s", config["output"]["figures_dir"])
    logger.info("  Tables   → %s", config["output"]["tables_dir"])
    logger.info("  Reports  → %s", config["output"]["reports_dir"])
    logger.info("  Logs     → %s", config["output"]["logs_dir"])


if __name__ == "__main__":
    main()
