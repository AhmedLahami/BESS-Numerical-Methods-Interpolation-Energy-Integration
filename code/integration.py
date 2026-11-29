"""
integration.py
==============
Phase 6 — Numerical Integration Methods

Implements and compares:
  A. Composite Trapezoidal Rule
  B. Composite Simpson's 1/3 Rule (with explicit handling of non-uniform
     grids and odd numbers of subintervals)

Computes:
  - Total energy exchanged with the battery (net, charge, discharge)
  - Energy as a function of time (cumulative) for SOC estimation
  - Comparison at different temporal resolutions: 1, 5, 10, 15 min

Mathematical background
-----------------------
Composite Trapezoidal (non-uniform Δt):
    E ≈ Σ_{i=0}^{N-2} (P_i + P_{i+1})/2 · Δt_i
    Error order: O(h²) globally for uniform grids.

Composite Simpson's 1/3 (uniform Δt, N odd number of intervals):
    E ≈ (h/3) · [P_0 + 4P_1 + 2P_2 + 4P_3 + … + 4P_{N-2} + P_{N-1}]
    Error order: O(h⁴) globally.

For non-uniform grids, local parabolic approximation is applied on each
consecutive triple of points, reverting to trapezoidal when spacing is
too irregular.
"""

import logging
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Conversion: 1 minute = 1/60 hour (for kW × h = kWh)
MIN_TO_H = 1.0 / 60.0


# ------------------------------------------------------------------ #
#  Zero-crossing detection                                            #
# ------------------------------------------------------------------ #

def find_zero_crossings(t: np.ndarray, p: np.ndarray) -> tuple:
    """
    Detect sign changes in P and insert linearly interpolated zero-crossing
    points. This ensures correct separation of charging and discharging energy.

    Parameters
    ----------
    t : 1-D array of time values (seconds)
    p : 1-D array of power values (kW)

    Returns
    -------
    t_ext : extended time array with crossing points inserted
    p_ext : extended power array (zero at crossing points)
    """
    t_ext = [t[0]]
    p_ext = [p[0]]

    for i in range(1, len(t)):
        if p[i - 1] * p[i] < 0:  # sign change detected
            # Linear interpolation for zero crossing
            # t_cross = t_{i-1} + |P_{i-1}| / (|P_{i-1}| + |P_i|) * Δt
            dt     = t[i] - t[i - 1]
            t_cross = t[i - 1] + abs(p[i - 1]) / (abs(p[i - 1]) + abs(p[i])) * dt
            t_ext.append(t_cross)
            p_ext.append(0.0)
        t_ext.append(t[i])
        p_ext.append(p[i])

    return np.array(t_ext), np.array(p_ext)


# ------------------------------------------------------------------ #
#  Composite Trapezoidal Rule                                         #
# ------------------------------------------------------------------ #

def trapezoidal_cumulative(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """
    Compute cumulative energy using the composite trapezoidal rule.

    Works for non-uniform time grids.

    E(t_i) = Σ_{k=0}^{i-1} (P_k + P_{k+1})/2 · Δt_k   [in kWh]

    Parameters
    ----------
    t : time array in seconds
    p : power array in kW

    Returns
    -------
    E_cumul : cumulative energy array in kWh, same length as t
              E_cumul[0] = 0.0
    """
    dt = np.diff(t)                        # Δt in seconds
    dt_h = dt / 3600.0                     # convert to hours
    avg_p = (p[:-1] + p[1:]) / 2.0        # average power per interval (kW)
    increments = avg_p * dt_h              # kWh per interval
    E_cumul = np.concatenate(([0.0], np.cumsum(increments)))
    return E_cumul


def trapezoidal_total(t: np.ndarray, p: np.ndarray) -> float:
    """Return total energy (kWh) using trapezoidal rule."""
    return float(trapezoidal_cumulative(t, p)[-1])


# ------------------------------------------------------------------ #
#  Composite Simpson's 1/3 Rule                                       #
# ------------------------------------------------------------------ #

def _is_uniform(t: np.ndarray, tol_pct: float = 1.0) -> bool:
    """
    Return True if the time grid is sufficiently uniform.
    Checks that all intervals are within tol_pct% of the median interval.
    """
    dt = np.diff(t)
    if len(dt) == 0:
        return True
    median_dt = np.median(dt)
    if median_dt == 0:
        return False
    variation = np.abs(dt - median_dt) / median_dt * 100.0
    return bool(np.all(variation < tol_pct))


def simpson_uniform_cumulative(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """
    Composite Simpson's 1/3 rule for a UNIFORM grid.

    If the number of intervals N is odd (N = len(t) - 1 is odd), the
    last interval is handled with the trapezoidal rule (documented).

    Uses step size h = (t[-1] - t[0]) / N (seconds → hours for kWh).

    Returns cumulative energy at each time point.
    """
    N = len(t) - 1  # number of intervals

    if N < 2:
        # Fall back to trapezoidal
        return trapezoidal_cumulative(t, p)

    h_s = (t[-1] - t[0]) / N          # uniform step in seconds
    h_h = h_s / 3600.0                # in hours

    E_cumul = np.zeros(len(t))

    # Apply Simpson's rule on pairs of intervals [i, i+1, i+2]
    i = 0
    running_total = 0.0
    E_at_points = [0.0]  # energy at t[0]

    # We need cumulative values at each point; for Simpson we accumulate
    # pair by pair and linearly interpolate intermediate points.
    while i < N - 1:
        # Simpson on [t_i, t_{i+1}, t_{i+2}]
        contrib = (h_h / 3.0) * (p[i] + 4.0 * p[i + 1] + p[i + 2])
        # Intermediate value at t_{i+1}: approximate with trapz from t_i
        mid_trapz = (p[i] + p[i + 1]) / 2.0 * h_h
        E_at_points.append(running_total + mid_trapz)
        running_total += contrib
        E_at_points.append(running_total)
        i += 2

    # If N is odd (one interval left over), handle with trapezoidal
    if i == N - 1:
        contrib_trapz = (p[N - 1] + p[N]) / 2.0 * h_h
        E_at_points.append(running_total + contrib_trapz)
        logger.debug("Simpson: last interval handled with trapezoidal rule (odd N=%d).", N)

    return np.array(E_at_points)


def simpson_nonuniform_cumulative(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """
    Simpson's rule adapted for non-uniform grids.

    On each pair of consecutive intervals [t_i, t_{i+1}, t_{i+2}],
    fits a parabola through the three points and integrates exactly.
    This is the generalised Simpson formula:

        ∫_{t_i}^{t_{i+2}} P dt ≈ (h1+h2)/6 · [P_i(2h1-h2)/h1
                                                 + P_{i+1}(h1+h2)²/(h1·h2)
                                                 + P_{i+2}(2h2-h1)/h2]

    where h1 = t_{i+1} - t_i, h2 = t_{i+2} - t_{i+1}.

    Falls back to trapezoidal for the last interval if N is odd.
    """
    N = len(t) - 1
    if N < 2:
        return trapezoidal_cumulative(t, p)

    E_at_points = [0.0]
    running_total = 0.0
    i = 0

    while i < N - 1:
        h1 = (t[i + 1] - t[i]) / 3600.0
        h2 = (t[i + 2] - t[i + 1]) / 3600.0

        # Generalised Simpson coefficient
        contrib = ((h1 + h2) / 6.0) * (
            p[i]     * (2.0 * h1 - h2) / h1 +
            p[i + 1] * (h1 + h2) ** 2 / (h1 * h2) +
            p[i + 2] * (2.0 * h2 - h1) / h2
        )

        # Intermediate cumulative (approximate with trapz for t_{i+1})
        mid_val = running_total + (p[i] + p[i + 1]) / 2.0 * h1
        E_at_points.append(mid_val)
        running_total += contrib
        E_at_points.append(running_total)
        i += 2

    if i == N - 1:
        h_last = (t[N] - t[N - 1]) / 3600.0
        contrib_last = (p[N - 1] + p[N]) / 2.0 * h_last
        E_at_points.append(running_total + contrib_last)

    return np.array(E_at_points)


def simpson_cumulative(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """
    Dispatcher: use uniform formula if grid is uniform, non-uniform otherwise.
    """
    if _is_uniform(t):
        return simpson_uniform_cumulative(t, p)
    else:
        logger.debug("Non-uniform time grid detected — using generalised Simpson formula.")
        return simpson_nonuniform_cumulative(t, p)


def simpson_total(t: np.ndarray, p: np.ndarray) -> float:
    """Return total energy (kWh) using Simpson's rule."""
    return float(simpson_cumulative(t, p)[-1])


# ------------------------------------------------------------------ #
#  Charge / Discharge energy separation                               #
# ------------------------------------------------------------------ #

def separate_charge_discharge(
    t: np.ndarray,
    p: np.ndarray,
    convention: str = "negative_charge"
) -> tuple:
    """
    Split battery power into charging and discharging components,
    correctly handling zero crossings.

    Parameters
    ----------
    t          : time array (seconds)
    p          : battery power array (kW)
    convention : 'negative_charge' or 'positive_charge'

    Returns
    -------
    t_ext     : extended time array (with zero-crossing points)
    p_charge  : non-negative charging power (kW)
    p_discharge: non-negative discharging power (kW)
    """
    # Insert zero crossing points to avoid mixed-sign intervals
    t_ext, p_ext = find_zero_crossings(t, p)

    if convention == "negative_charge":
        # P_BAT < 0 → charging, P_BAT > 0 → discharging
        p_charge    = np.maximum(-p_ext, 0.0)   # magnitude of charging power
        p_discharge = np.maximum( p_ext, 0.0)   # magnitude of discharging power
    else:  # positive_charge
        p_charge    = np.maximum( p_ext, 0.0)
        p_discharge = np.maximum(-p_ext, 0.0)

    return t_ext, p_charge, p_discharge


# ------------------------------------------------------------------ #
#  Integration experiment at multiple resolutions                     #
# ------------------------------------------------------------------ #

def resample_to_resolution(
    df: pd.DataFrame,
    time_col: str,
    p_bat_col: str,
    resolution_min: int
) -> tuple:
    """
    Resample data to the given resolution by selecting every nth row.

    Parameters
    ----------
    df             : clean DataFrame with 1-minute resolution
    time_col       : name of timestamp column
    p_bat_col      : name of power column
    resolution_min : target resolution in minutes

    Returns
    -------
    t_s : time array in seconds (from start)
    p   : power array in kW
    ts  : timestamp array
    """
    sub = df[[time_col, p_bat_col]].dropna().copy()
    sub = sub.sort_values(time_col).reset_index(drop=True)

    step = resolution_min  # since base is 1-minute
    sub = sub.iloc[::step].reset_index(drop=True)

    t0  = sub[time_col].iloc[0]
    t_s = (sub[time_col] - t0).dt.total_seconds().values
    p   = sub[p_bat_col].values
    ts  = sub[time_col].values

    return t_s, p, ts


def run_integration_experiment(
    df: pd.DataFrame,
    col_map: dict,
    config: dict
) -> tuple:
    """
    Compare trapezoidal and Simpson integration at multiple resolutions.

    Parameters
    ----------
    df      : full cleaned DataFrame (1-min resolution)
    col_map : dict
    config  : dict

    Returns
    -------
    results_df    : pd.DataFrame — energy comparison table
    cumul_data    : dict         — cumulative energy arrays for plotting
    """
    time_col      = col_map["time"]
    p_bat_col     = col_map["p_bat"]
    resolutions   = config["integration"]["resolutions"]
    ref_res       = config["integration"]["reference_resolution"]
    convention    = config.get("power_convention", "negative_charge")

    rows = []
    cumul_data = {}

    # Compute reference at finest resolution
    t_ref, p_ref, ts_ref = resample_to_resolution(df, time_col, p_bat_col, ref_res)
    t_ref_ext, p_charge_ref, p_disch_ref = separate_charge_discharge(t_ref, p_ref, convention)

    E_ref_net    = trapezoidal_total(t_ref, p_ref)
    E_ref_charge = trapezoidal_total(t_ref_ext, p_charge_ref)
    E_ref_disch  = trapezoidal_total(t_ref_ext, p_disch_ref)

    logger.info("Reference (%d-min Trapz): E_net=%.4f, E_charge=%.4f, E_disch=%.4f kWh",
                ref_res, E_ref_net, E_ref_charge, E_ref_disch)

    for res in resolutions:
        t_s, p, ts = resample_to_resolution(df, time_col, p_bat_col, res)
        t_ext, p_ch, p_dis = separate_charge_discharge(t_s, p, convention)

        # --- Trapezoidal ---
        t0_tr = time.perf_counter()
        E_tr_cum    = trapezoidal_cumulative(t_s, p)
        E_tr_ch_cum = trapezoidal_cumulative(t_ext, p_ch)
        E_tr_di_cum = trapezoidal_cumulative(t_ext, p_dis)
        time_tr = time.perf_counter() - t0_tr

        E_tr_net = E_tr_cum[-1]
        E_tr_ch  = E_tr_ch_cum[-1]
        E_tr_di  = E_tr_di_cum[-1]

        # --- Simpson ---
        t0_si = time.perf_counter()
        E_si_cum    = simpson_cumulative(t_s, p)
        E_si_ch_cum = simpson_cumulative(t_ext, p_ch)
        E_si_di_cum = simpson_cumulative(t_ext, p_dis)
        time_si = time.perf_counter() - t0_si

        E_si_net = E_si_cum[-1]
        E_si_ch  = E_si_ch_cum[-1]
        E_si_di  = E_si_di_cum[-1]

        # Relative errors vs reference (only meaningful for res > ref_res)
        rel_err_tr = abs(E_tr_net - E_ref_net) / (abs(E_ref_net) + 1e-9) * 100
        rel_err_si = abs(E_si_net - E_ref_net) / (abs(E_ref_net) + 1e-9) * 100

        rows.append({
            "resolution_min":       res,
            "method":               "Trapezoidal",
            "E_net_kWh":            round(E_tr_net, 4),
            "E_charge_kWh":         round(E_tr_ch,  4),
            "E_discharge_kWh":      round(E_tr_di,  4),
            "diff_vs_simpson_kWh":  round(E_tr_net - E_si_net, 6),
            "rel_error_vs_ref_pct": round(rel_err_tr, 4),
            "computation_time_s":   round(time_tr, 6),
        })
        rows.append({
            "resolution_min":       res,
            "method":               "Simpson",
            "E_net_kWh":            round(E_si_net, 4),
            "E_charge_kWh":         round(E_si_ch,  4),
            "E_discharge_kWh":      round(E_si_di,  4),
            "diff_vs_simpson_kWh":  round(E_si_net - E_tr_net, 6),
            "rel_error_vs_ref_pct": round(rel_err_si, 4),
            "computation_time_s":   round(time_si, 6),
        })

        cumul_data[res] = {
            "timestamps":   ts,
            "t_s":          t_s,
            "p":            p,
            "E_trapz_cum":  E_tr_cum,
            "E_simp_cum":   E_si_cum,
            "E_trapz_ch":   E_tr_ch_cum,
            "E_trapz_di":   E_tr_di_cum,
            "E_simp_ch":    E_si_ch_cum,
            "E_simp_di":    E_si_di_cum,
            "p_charge":     p_ch,
            "p_discharge":  p_dis,
            "t_ext":        t_ext,
        }

        logger.info(
            "Resolution %2d-min | Trapz: net=%8.4f ch=%8.4f di=%8.4f | "
            "Simps: net=%8.4f ch=%8.4f di=%8.4f kWh",
            res, E_tr_net, E_tr_ch, E_tr_di,
                 E_si_net, E_si_ch, E_si_di
        )

    results_df = pd.DataFrame(rows)
    return results_df, cumul_data
