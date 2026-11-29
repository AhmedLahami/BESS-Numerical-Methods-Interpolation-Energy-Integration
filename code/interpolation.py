"""
interpolation.py
================
Phase 5 — Polynomial Interpolation Methods

Implements and compares:
  A. Local Lagrange interpolation (degree 3, using 4 neighbouring points)
  B. Cubic spline interpolation (natural boundary conditions)

Both methods are applied to the battery power time series. An experiment
subsamples the 1-minute data at 5, 10, 15 minute intervals and reconstructs
the intermediate values, validating against the held-out 1-minute observations.

Mathematical background
-----------------------
Lagrange polynomial (degree n, using n+1 nodes x_0…x_n):
    L(x) = Σ_{k=0}^{n} y_k · ℓ_k(x)
    ℓ_k(x) = Π_{j≠k} (x - x_j) / (x_k - x_j)

Cubic spline:
    On each interval [x_i, x_{i+1}], S(x) is a cubic polynomial.
    Continuity of S, S', S'' is enforced at all interior nodes.
    Natural BC: S''(x_0) = S''(x_n) = 0.
"""

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import CubicSpline

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ #
#  Local Lagrange interpolation — pure Python/NumPy implementation   #
# ------------------------------------------------------------------ #

def lagrange_basis(x_nodes: np.ndarray, k: int, x: np.ndarray) -> np.ndarray:
    """
    Compute the k-th Lagrange basis polynomial evaluated at points x.

    ℓ_k(x) = Π_{j≠k} (x - x_j) / (x_k - x_j)

    Parameters
    ----------
    x_nodes : array of shape (n+1,)  — interpolation nodes
    k       : int                     — index of the basis polynomial
    x       : array of shape (m,)     — evaluation points

    Returns
    -------
    array of shape (m,)
    """
    result = np.ones_like(x, dtype=float)
    for j in range(len(x_nodes)):
        if j != k:
            denom = x_nodes[k] - x_nodes[j]
            if abs(denom) < 1e-15:
                raise ValueError(f"Duplicate nodes at indices {k} and {j}.")
            result *= (x - x_nodes[j]) / denom
    return result


def lagrange_interpolate_local(
    t_known: np.ndarray,
    y_known: np.ndarray,
    t_query: np.ndarray,
    degree: int = 3
) -> np.ndarray:
    """
    Local Lagrange interpolation using (degree+1) nearest neighbours.

    For each query point t*, selects the (degree+1) nearest known points
    and evaluates the Lagrange polynomial through those points only.
    This avoids the global Runge oscillation phenomenon.

    Parameters
    ----------
    t_known : 1-D array  — time values of known observations (sorted)
    y_known : 1-D array  — power values at known observations
    t_query : 1-D array  — time points to estimate
    degree  : int        — polynomial degree (default 3 → 4 nodes)

    Returns
    -------
    y_interp : 1-D array of estimated values
    """
    n_nodes = degree + 1
    n_known = len(t_known)

    if n_known < n_nodes:
        raise ValueError(
            f"Need at least {n_nodes} known points for degree-{degree} Lagrange; got {n_known}."
        )

    y_interp = np.empty(len(t_query), dtype=float)

    for i, tq in enumerate(t_query):
        # Find index of nearest known point
        idx_center = np.searchsorted(t_known, tq, side="left")
        idx_center = np.clip(idx_center, 0, n_known - 1)

        # Build symmetric stencil of size n_nodes
        half = n_nodes // 2
        idx_start = idx_center - half
        idx_start = np.clip(idx_start, 0, n_known - n_nodes)
        idx_end   = idx_start + n_nodes

        x_nodes = t_known[idx_start:idx_end]
        y_nodes = y_known[idx_start:idx_end]

        # Evaluate Lagrange polynomial at tq
        val = 0.0
        for k in range(n_nodes):
            basis_k = lagrange_basis(x_nodes, k, np.array([tq]))[0]
            val += y_nodes[k] * basis_k

        y_interp[i] = val

    return y_interp


# ------------------------------------------------------------------ #
#  Cubic Spline — using SciPy (natural BC)                           #
# ------------------------------------------------------------------ #

def cubic_spline_interpolate(
    t_known: np.ndarray,
    y_known: np.ndarray,
    t_query: np.ndarray,
    bc_type: str = "natural"
) -> np.ndarray:
    """
    Cubic spline interpolation using SciPy's CubicSpline.

    The 'natural' boundary condition sets S''(t_0) = S''(t_n) = 0,
    which minimises the total curvature of the interpolant and avoids
    artificial endpoint oscillations.

    Parameters
    ----------
    t_known : 1-D array  — known time points (sorted, no duplicates)
    y_known : 1-D array  — power values at known points
    t_query : 1-D array  — query time points
    bc_type : str        — 'natural', 'clamped', or 'not-a-knot'

    Returns
    -------
    y_interp : 1-D array
    """
    cs = CubicSpline(t_known, y_known, bc_type=bc_type)
    return cs(t_query)


# ------------------------------------------------------------------ #
#  Error metrics                                                      #
# ------------------------------------------------------------------ #

def compute_error_metrics(y_true: np.ndarray, y_pred: np.ndarray, label: str = "") -> dict:
    """
    Compute MAE, RMSE, MaxAE, and MBE between true and predicted values.

    Parameters
    ----------
    y_true : 1-D array — reference values
    y_pred : 1-D array — estimated values
    label  : str       — name for logging

    Returns
    -------
    dict with keys: label, MAE, RMSE, MaxAE, MBE
    """
    errors = y_pred - y_true
    mae   = float(np.mean(np.abs(errors)))
    rmse  = float(np.sqrt(np.mean(errors ** 2)))
    maxae = float(np.max(np.abs(errors)))
    mbe   = float(np.mean(errors))

    logger.info("%-40s | MAE=%8.4f | RMSE=%8.4f | MaxAE=%8.4f | MBE=%+8.4f",
                label, mae, rmse, maxae, mbe)
    return {"label": label, "MAE": mae, "RMSE": rmse, "MaxAE": maxae, "MBE": mbe}


# ------------------------------------------------------------------ #
#  Interpolation experiment                                           #
# ------------------------------------------------------------------ #

def run_interpolation_experiment(
    df: pd.DataFrame,
    col_map: dict,
    config: dict
) -> tuple:
    """
    Run the interpolation experiment:
      1. Use original 1-minute data as reference.
      2. Subsample at each configured step (5, 10, 15 min).
      3. Reconstruct missing 1-minute values using Lagrange and cubic spline.
      4. Compute error metrics.

    Parameters
    ----------
    df       : pd.DataFrame — cleaned full dataset (1-min resolution)
    col_map  : dict
    config   : dict

    Returns
    -------
    results_df    : pd.DataFrame — error metrics per method/resolution
    interp_data   : dict         — interpolated arrays for plotting
    """
    time_col  = col_map["time"]
    p_bat_col = col_map["p_bat"]
    steps     = config["interpolation"]["sampling_steps"]
    degree    = config["interpolation"].get("lagrange_degree", 3)

    # Use a representative sub-period for interpolation experiment
    # (one full week in July — good PV cycling; adjust via config if needed)
    sub = df[[time_col, p_bat_col]].dropna().copy()
    sub = sub.sort_values(time_col).reset_index(drop=True)

    # Use July 2019 for the interpolation experiment (rich dynamics)
    mask_july = (sub[time_col] >= "2019-07-01") & (sub[time_col] < "2019-07-08")
    sub_exp = sub[mask_july].copy()
    if len(sub_exp) < 100:
        logger.warning("July 2019 data has only %d rows; using first 10080 rows instead.", len(sub_exp))
        sub_exp = sub.iloc[:10080].copy()

    logger.info("Interpolation experiment: %d reference points (1-min).", len(sub_exp))

    # Convert timestamps to seconds for numeric computation
    t_ref = (sub_exp[time_col] - sub_exp[time_col].iloc[0]).dt.total_seconds().values
    y_ref = sub_exp[p_bat_col].values

    all_results = []
    interp_data = {}

    for step in steps:
        logger.info("--- Subsampling at %d-min intervals ---", step)

        # Subsample: keep every 'step'-th observation
        sub_idx    = np.arange(0, len(t_ref), step)
        t_sparse   = t_ref[sub_idx]
        y_sparse   = y_ref[sub_idx]

        # Points to interpolate: all 1-min points NOT in the sparse set
        all_idx    = np.arange(len(t_ref))
        query_idx  = np.setdiff1d(all_idx, sub_idx)
        t_query    = t_ref[query_idx]
        y_query    = y_ref[query_idx]  # ground truth for validation

        # --- Lagrange ---
        t0 = time.perf_counter()
        y_lagrange = lagrange_interpolate_local(t_sparse, y_sparse, t_query, degree=degree)
        t_lagrange = time.perf_counter() - t0

        metrics_lag = compute_error_metrics(
            y_query, y_lagrange,
            label=f"Lagrange  ({step}-min step)"
        )
        metrics_lag["method"]    = "Lagrange"
        metrics_lag["step_min"]  = step
        metrics_lag["time_s"]    = round(t_lagrange, 4)
        all_results.append(metrics_lag)

        # --- Cubic Spline ---
        t0 = time.perf_counter()
        y_spline = cubic_spline_interpolate(t_sparse, y_sparse, t_query)
        t_spline = time.perf_counter() - t0

        metrics_spl = compute_error_metrics(
            y_query, y_spline,
            label=f"Cub.Spline({step}-min step)"
        )
        metrics_spl["method"]   = "CubicSpline"
        metrics_spl["step_min"] = step
        metrics_spl["time_s"]   = round(t_spline, 4)
        all_results.append(metrics_spl)

        # Store for plotting
        interp_data[step] = {
            "t_ref":      t_ref,
            "y_ref":      y_ref,
            "t_sparse":   t_sparse,
            "y_sparse":   y_sparse,
            "t_query":    t_query,
            "y_query":    y_query,
            "y_lagrange": y_lagrange,
            "y_spline":   y_spline,
            "timestamps_ref":    sub_exp[time_col].values,
            "timestamps_sparse": sub_exp[time_col].values[sub_idx],
            "timestamps_query":  sub_exp[time_col].values[query_idx],
        }

    results_df = pd.DataFrame(all_results)
    return results_df, interp_data
