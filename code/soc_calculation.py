"""
soc_calculation.py
==================
Phase 7 — State of Charge (SOC) Estimation

Estimates SOC(t) using Coulomb counting (charge integration) from the
battery power measurements, then compares against SOC_REAL reference.

SOC Formula (AC-side measurement):
    SOC(t) = SOC_0 + (100 / C_nominal) ×
             [ η_c · E_charge(t) - E_discharge(t) / η_d ]

Where:
    SOC_0        : initial SOC (%)
    C_nominal    : nominal battery capacity (kWh)
    η_c          : charging efficiency (dimensionless)
    η_d          : discharging efficiency (dimensionless)
    E_charge(t)  : cumulative charging energy up to time t (kWh)
    E_discharge(t): cumulative discharging energy up to time t (kWh)

If power is measured at DC terminals (measurement_location='dc'),
efficiency is not applied to avoid double-counting.

Four SOC variants are computed:
    1. Trapezoidal integration of original 1-min power
    2. Simpson integration of original 1-min power
    3. Trapezoidal integration of Lagrange-interpolated power
    4. Simpson integration of Lagrange-interpolated power

Two efficiency scenarios are run:
    - Ideal: η_c = η_d = 1.0
    - Realistic: η_c = η_d = 0.95 (assumption — see documentation)
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from integration import (
    trapezoidal_cumulative,
    simpson_cumulative,
    separate_charge_discharge,
)
from interpolation import lagrange_interpolate_local, cubic_spline_interpolate

logger = logging.getLogger(__name__)


def estimate_soc(
    E_charge_cumul: np.ndarray,
    E_discharge_cumul: np.ndarray,
    soc_initial: float,
    capacity_kwh: float,
    eta_charge: float = 1.0,
    eta_discharge: float = 1.0,
    measurement_location: str = "ac"
) -> np.ndarray:
    """
    Compute cumulative SOC(t) from energy arrays.

    Parameters
    ----------
    E_charge_cumul    : cumulative charging energy array (kWh), length N
    E_discharge_cumul : cumulative discharging energy array (kWh), length N
    soc_initial       : initial SOC in % (e.g. 60.15)
    capacity_kwh      : nominal battery capacity (kWh)
    eta_charge        : charging efficiency [0, 1]
    eta_discharge     : discharging efficiency [0, 1]
    measurement_location : 'ac' or 'dc'

    Returns
    -------
    soc : SOC array in %, same length as E_charge_cumul
    """
    if capacity_kwh <= 0:
        raise ValueError(f"Battery capacity must be positive; got {capacity_kwh}.")

    if measurement_location == "ac":
        delta_soc = (100.0 / capacity_kwh) * (
            eta_charge * E_charge_cumul
            - E_discharge_cumul / eta_discharge
        )
    else:  # DC measurement — do not apply efficiency
        delta_soc = (100.0 / capacity_kwh) * (
            E_charge_cumul - E_discharge_cumul
        )

    return soc_initial + delta_soc


def run_soc_calculation(
    df: pd.DataFrame,
    col_map: dict,
    config: dict,
    interp_data: dict = None
) -> tuple:
    """
    Run all SOC estimation variants and return results.

    Parameters
    ----------
    df          : clean 1-min DataFrame
    col_map     : column mapping dict
    config      : YAML config dict
    interp_data : output from run_interpolation_experiment (for
                  interpolated SOC variants), or None

    Returns
    -------
    soc_df      : pd.DataFrame with time + all SOC columns + SOC_REAL
    soc_metrics : pd.DataFrame with error metrics for each variant
    """
    time_col     = col_map["time"]
    p_bat_col    = col_map["p_bat"]
    soc_col      = col_map["soc_real"]
    ess_max_col  = col_map["ess_max"]
    ess_ini_col  = col_map["ess_ini"]
    convention   = config.get("power_convention", "negative_charge")
    meas_loc     = config.get("measurement_location", "ac")
    bat_cfg      = config.get("battery", {})
    eff_cfg      = config.get("efficiency", {})
    degree       = config["interpolation"].get("lagrange_degree", 3)

    # ----- Get capacity -----
    if bat_cfg.get("read_from_data", True) and ess_max_col in df.columns:
        cap_vals = pd.to_numeric(df[ess_max_col], errors="coerce").dropna()
        capacity_kwh = float(cap_vals.iloc[0]) if len(cap_vals) > 0 else bat_cfg["nominal_capacity_kwh"]
        logger.info("Battery capacity read from data: %.4f kWh", capacity_kwh)
    else:
        capacity_kwh = bat_cfg["nominal_capacity_kwh"]
        logger.info("Battery capacity from config: %.4f kWh", capacity_kwh)

    # ----- Prepare time series -----
    sub = df[[time_col, p_bat_col, soc_col]].dropna(subset=[time_col, p_bat_col]).copy()
    sub = sub.sort_values(time_col).reset_index(drop=True)

    t0   = sub[time_col].iloc[0]
    t_s  = (sub[time_col] - t0).dt.total_seconds().values
    p    = sub[p_bat_col].values

    # SOC reference (may have NaN gaps)
    soc_ref = pd.to_numeric(sub[soc_col], errors="coerce").values

    # Initial SOC from data
    first_valid = pd.to_numeric(sub[soc_col], errors="coerce").first_valid_index()
    if first_valid is not None:
        soc_initial = float(sub[soc_col].iloc[first_valid])
    else:
        soc_initial = 60.0
        logger.warning("No valid SOC_REAL found; assuming SOC_initial = 60.0%%.")
    logger.info("SOC initial: %.4f%%", soc_initial)

    # ----- Charge/discharge separation -----
    t_ext, p_ch, p_dis = separate_charge_discharge(t_s, p, convention)

    # Note: cumulative arrays from the extended grid must be re-sampled
    # back to the original t_s grid for SOC comparison with SOC_REAL.
    # We use linear interpolation for this re-sampling.

    def resamp_to_original(t_ext_arr, E_arr, t_target):
        """Linearly interpolate cumulative energy from extended to original grid."""
        return np.interp(t_target, t_ext_arr, E_arr)

    # ----- Efficiency scenarios -----
    scenarios = {
        "ideal":     eff_cfg.get("ideal",    {"eta_charge": 1.0, "eta_discharge": 1.0}),
        "realistic": eff_cfg.get("realistic", {"eta_charge": 0.95, "eta_discharge": 0.95}),
    }

    soc_results  = {"time": sub[time_col].values, "SOC_REAL": soc_ref}
    metric_rows  = []

    for scen_name, efficiencies in scenarios.items():
        eta_c = efficiencies["eta_charge"]
        eta_d = efficiencies["eta_discharge"]
        logger.info("--- Scenario: %s (η_c=%.2f, η_d=%.2f) ---", scen_name, eta_c, eta_d)

        # 1. Trapezoidal — original 1-min power
        E_ch_tr  = resamp_to_original(t_ext, trapezoidal_cumulative(t_ext, p_ch), t_s)
        E_di_tr  = resamp_to_original(t_ext, trapezoidal_cumulative(t_ext, p_dis), t_s)
        soc_tr   = estimate_soc(E_ch_tr, E_di_tr, soc_initial, capacity_kwh,
                                 eta_c, eta_d, meas_loc)
        key = f"SOC_Trapz_orig_{scen_name}"
        soc_results[key] = soc_tr

        # 2. Simpson — original 1-min power
        E_ch_si  = resamp_to_original(t_ext, simpson_cumulative(t_ext, p_ch), t_s)
        E_di_si  = resamp_to_original(t_ext, simpson_cumulative(t_ext, p_dis), t_s)
        soc_si   = estimate_soc(E_ch_si, E_di_si, soc_initial, capacity_kwh,
                                 eta_c, eta_d, meas_loc)
        key = f"SOC_Simps_orig_{scen_name}"
        soc_results[key] = soc_si

        # 3 & 4. Using interpolated power (5-min step upsampled to 1-min)
        # Subsample to 5-min and interpolate back using Lagrange and spline
        step = 5
        idx_sparse = np.arange(0, len(t_s), step)
        t_sparse = t_s[idx_sparse]
        p_sparse = p[idx_sparse]

        # Query the original 1-min grid (excluding the sparse points)
        # but for SOC we need ALL 1-min points — reconstruct full 1-min grid
        y_lagrange_full = lagrange_interpolate_local(t_sparse, p_sparse, t_s, degree=degree)
        y_spline_full   = cubic_spline_interpolate(t_sparse, p_sparse, t_s)

        for method_name, p_interp in [("Lagrange", y_lagrange_full), ("Spline", y_spline_full)]:
            t_ext_i, p_ch_i, p_di_i = separate_charge_discharge(t_s, p_interp, convention)

            E_ch_tr_i = resamp_to_original(t_ext_i, trapezoidal_cumulative(t_ext_i, p_ch_i), t_s)
            E_di_tr_i = resamp_to_original(t_ext_i, trapezoidal_cumulative(t_ext_i, p_di_i), t_s)
            soc_tr_i  = estimate_soc(E_ch_tr_i, E_di_tr_i, soc_initial, capacity_kwh,
                                      eta_c, eta_d, meas_loc)
            key = f"SOC_Trapz_{method_name}_{scen_name}"
            soc_results[key] = soc_tr_i

            E_ch_si_i = resamp_to_original(t_ext_i, simpson_cumulative(t_ext_i, p_ch_i), t_s)
            E_di_si_i = resamp_to_original(t_ext_i, simpson_cumulative(t_ext_i, p_di_i), t_s)
            soc_si_i  = estimate_soc(E_ch_si_i, E_di_si_i, soc_initial, capacity_kwh,
                                      eta_c, eta_d, meas_loc)
            key = f"SOC_Simps_{method_name}_{scen_name}"
            soc_results[key] = soc_si_i

        # ----- Error metrics vs SOC_REAL -----
        valid_mask = ~np.isnan(soc_ref)

        for key, soc_arr in soc_results.items():
            if key in ("time", "SOC_REAL"):
                continue
            if scen_name not in key:
                continue
            y_true = soc_ref[valid_mask]
            y_pred = soc_arr[valid_mask]
            if len(y_true) == 0:
                continue
            errors = y_pred - y_true
            metric_rows.append({
                "variant":        key,
                "scenario":       scen_name,
                "MAE_pct":        round(float(np.mean(np.abs(errors))),  4),
                "RMSE_pct":       round(float(np.sqrt(np.mean(errors**2))), 4),
                "MBE_pct":        round(float(np.mean(errors)),           4),
                "MaxAE_pct":      round(float(np.max(np.abs(errors))),    4),
                "SOC_max_pct":    round(float(np.max(soc_arr)),           2),
                "SOC_min_pct":    round(float(np.min(soc_arr)),           2),
                "n_above_100":    int(np.sum(soc_arr > 100)),
                "n_below_0":      int(np.sum(soc_arr < 0)),
            })
            logger.info("%-40s MAE=%.4f RMSE=%.4f MaxAE=%.4f MBE=%+.4f %%",
                        key, metric_rows[-1]["MAE_pct"],
                        metric_rows[-1]["RMSE_pct"],
                        metric_rows[-1]["MaxAE_pct"],
                        metric_rows[-1]["MBE_pct"])

    soc_df     = pd.DataFrame(soc_results)
    soc_metrics = pd.DataFrame(metric_rows)

    return soc_df, soc_metrics
