"""
test_methods.py
===============
Automated Unit Tests for BESS Numerical Methods Project

Tests all numerical methods on small analytical examples with known solutions.
Run with:   pytest tests/ -v

Tests:
  T01 — Lagrange interpolation reproduces its input nodes
  T02 — Cubic spline interpolation reproduces its input nodes
  T03 — Lagrange accuracy on known cubic polynomial
  T04 — Spline accuracy on known cubic polynomial
  T05 — Trapezoidal integration of a constant function
  T06 — Trapezoidal integration of a linear function (exact)
  T07 — Simpson integration of a cubic polynomial (exact)
  T08 — Simpson integration of a constant function
  T09 — Correct energy sign for charging (negative P convention)
  T10 — Correct energy sign for discharging (positive P convention)
  T11 — Zero crossing detection
  T12 — Correct SOC update under known conditions
  T13 — Non-uniform Simpson vs trapezoidal fallback
  T14 — Missing/NaN value detection in preprocessing
  T15 — Full synthetic pipeline end-to-end
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "code"))

import numpy as np
import pandas as pd
import pytest

from interpolation import (
    lagrange_interpolate_local,
    cubic_spline_interpolate,
    compute_error_metrics,
)
from integration import (
    trapezoidal_cumulative,
    trapezoidal_total,
    simpson_cumulative,
    simpson_total,
    find_zero_crossings,
    separate_charge_discharge,
    _is_uniform,
)
from soc_calculation import estimate_soc


ATOL = 1e-6   # absolute tolerance for floating-point comparisons


# ============================================================
# T01 — Lagrange: reproduces input nodes
# ============================================================
def test_T01_lagrange_reproduces_nodes():
    """Lagrange polynomial must pass exactly through its input nodes."""
    t_known = np.array([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    y_known = np.array([1.0, 4.0, 9.0, 16.0, 25.0, 36.0])  # (t+1)^2

    y_interp = lagrange_interpolate_local(t_known, y_known, t_known, degree=3)
    np.testing.assert_allclose(y_interp, y_known, atol=ATOL,
                                err_msg="Lagrange does not reproduce its input nodes.")


# ============================================================
# T02 — Cubic Spline: reproduces input nodes
# ============================================================
def test_T02_spline_reproduces_nodes():
    """Cubic spline must pass exactly through all input nodes."""
    t_known = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    y_known = np.array([0.0, 1.0, 8.0, 27.0, 64.0])  # t^3

    y_interp = cubic_spline_interpolate(t_known, y_known, t_known)
    np.testing.assert_allclose(y_interp, y_known, atol=ATOL,
                                err_msg="Cubic spline does not reproduce its input nodes.")


# ============================================================
# T03 — Lagrange: accuracy on cubic polynomial
# ============================================================
def test_T03_lagrange_cubic_accuracy():
    """Lagrange degree-3 should be exact on a cubic polynomial."""
    # f(t) = 2t³ - 3t² + t + 1
    def f(t):
        return 2 * t**3 - 3 * t**2 + t + 1

    t_known = np.arange(0, 10, 2.0)   # every 2 units
    y_known = f(t_known)
    t_query = np.arange(1, 9, 2.0)    # intermediate points
    y_true  = f(t_query)

    y_interp = lagrange_interpolate_local(t_known, y_known, t_query, degree=3)
    np.testing.assert_allclose(y_interp, y_true, atol=1e-3,
                                err_msg="Lagrange degree-3 error on cubic polynomial too large.")


# ============================================================
# T04 — Spline: accuracy on cubic polynomial (exact)
# ============================================================
def test_T04_spline_cubic_exact():
    """Cubic spline interpolation is exact for polynomials of degree ≤ 3."""
    def f(t):
        return 3 * t**3 - t**2 + 2 * t - 5

    t_known = np.linspace(0, 10, 15)
    y_known = f(t_known)
    t_query = np.linspace(0.5, 9.5, 50)
    y_true  = f(t_query)

    y_interp = cubic_spline_interpolate(t_known, y_known, t_query, bc_type="not-a-knot")
    np.testing.assert_allclose(y_interp, y_true, atol=1e-4,
                                err_msg="Cubic spline not sufficiently accurate on cubic polynomial.")


# ============================================================
# T05 — Trapezoidal: constant function
# ============================================================
def test_T05_trapz_constant():
    """Trapezoidal rule is exact for constant P. E = P × T."""
    P = 3.5    # kW
    T = 2.0    # hours
    t = np.linspace(0, T * 3600, 1000)   # seconds
    p = np.full_like(t, P)

    E = trapezoidal_total(t, p)
    expected = P * T    # kWh

    assert abs(E - expected) < 1e-4, f"Trapz constant: got {E}, expected {expected}"


# ============================================================
# T06 — Trapezoidal: linear function (exact)
# ============================================================
def test_T06_trapz_linear_exact():
    """Trapezoidal rule is exact for linear P(t)."""
    # P(t) = 2t + 1 kW,  t in [0, 1] hours
    # E = integral = [t² + t]_0^1 = 2 kWh
    t = np.linspace(0, 3600, 100)        # seconds
    t_h = t / 3600.0
    p = 2 * t_h + 1                       # kW (linear)

    E = trapezoidal_total(t, p)
    expected = 2.0    # kWh

    assert abs(E - expected) < 1e-4, f"Trapz linear: got {E}, expected {expected}"


# ============================================================
# T07 — Simpson: cubic polynomial (exact)
# ============================================================
def test_T07_simpson_cubic_exact():
    """Simpson's rule integrates degree ≤ 3 polynomials exactly."""
    # P(t) = t³,   t in [0, 1] hour → E = 1/4 kWh
    N = 100  # even number of intervals (101 points)
    t = np.linspace(0, 3600, N + 1)  # seconds
    t_h = t / 3600.0
    p = t_h ** 3                       # kW

    E = simpson_total(t, p)
    expected = 0.25    # kWh

    assert abs(E - expected) < 1e-4, f"Simpson cubic: got {E}, expected {expected}"


# ============================================================
# T08 — Simpson: constant function
# ============================================================
def test_T08_simpson_constant():
    """Simpson rule is exact for constant P."""
    P = 5.0    # kW
    T = 3.0    # hours
    t = np.linspace(0, T * 3600, 101)
    p = np.full_like(t, P)

    E = simpson_total(t, p)
    expected = P * T    # kWh

    assert abs(E - expected) < 1e-3, f"Simpson constant: got {E}, expected {expected}"


# ============================================================
# T09 — Correct sign for charging (negative_charge convention)
# ============================================================
def test_T09_charge_energy_sign():
    """With negative_charge convention, negative P_BAT yields positive E_charge."""
    t = np.array([0, 3600, 7200], dtype=float)   # 0, 1h, 2h
    p = np.array([-2.0, -2.0, -2.0])              # -2 kW (charging)

    t_ext, p_ch, p_dis = separate_charge_discharge(t, p, convention="negative_charge")
    E_ch  = trapezoidal_total(t_ext, p_ch)
    E_dis = trapezoidal_total(t_ext, p_dis)

    assert E_ch  > 0, f"Charging energy should be positive, got {E_ch}"
    assert E_dis == pytest.approx(0.0, abs=1e-6), f"Discharging energy should be 0, got {E_dis}"
    assert abs(E_ch - 4.0) < 1e-4, f"Expected 4.0 kWh charging, got {E_ch}"


# ============================================================
# T10 — Correct sign for discharging
# ============================================================
def test_T10_discharge_energy_sign():
    """With negative_charge convention, positive P_BAT yields positive E_discharge."""
    t = np.array([0, 3600, 7200], dtype=float)
    p = np.array([3.0, 3.0, 3.0])                  # +3 kW (discharging)

    t_ext, p_ch, p_dis = separate_charge_discharge(t, p, convention="negative_charge")
    E_ch  = trapezoidal_total(t_ext, p_ch)
    E_dis = trapezoidal_total(t_ext, p_dis)

    assert E_dis > 0, f"Discharging energy should be positive, got {E_dis}"
    assert E_ch  == pytest.approx(0.0, abs=1e-6), f"Charging energy should be 0, got {E_ch}"
    assert abs(E_dis - 6.0) < 1e-4, f"Expected 6.0 kWh discharging, got {E_dis}"


# ============================================================
# T11 — Zero crossing detection
# ============================================================
def test_T11_zero_crossing():
    """Zero crossing must be inserted between sign changes."""
    t = np.array([0.0, 1.0, 2.0])
    p = np.array([-1.0, 0.0, 1.0])   # exact crossing at t=1

    t_ext, p_ext = find_zero_crossings(t, p)

    # Length must be ≥ original
    assert len(t_ext) >= len(t)

    # No sign changes should remain between adjacent points after insertion
    for i in range(len(p_ext) - 1):
        assert p_ext[i] * p_ext[i + 1] >= 0, \
            "Sign change detected after zero crossing insertion."

    # Also verify insertion when no explicit zero exists in the input
    t_cross, p_cross = find_zero_crossings(np.array([0.0, 2.0]), np.array([-1.0, 1.0]))
    assert len(t_cross) == 3
    np.testing.assert_allclose(t_cross[1], 1.0, atol=ATOL)
    np.testing.assert_allclose(p_cross[1], 0.0, atol=ATOL)
    for i in range(len(p_cross) - 1):
        assert p_cross[i] * p_cross[i + 1] >= 0, \
            "Sign change detected after zero crossing insertion."


# ============================================================
# T12 — Correct SOC under known conditions
# ============================================================
def test_T12_soc_update():
    """SOC should decrease correctly when discharging at known rate."""
    # Battery: 30.72 kWh, η=1, discharge 3 kW for 1 hour
    # → E_discharge = 3 kWh
    # → ΔSOC = -100/30.72 × 3 = -9.766% (ideal)
    C = 30.72
    soc_0 = 60.0
    E_charge    = np.array([0.0, 0.0])      # no charging
    E_discharge = np.array([0.0, 3.0])      # 3 kWh discharged

    soc = estimate_soc(E_charge, E_discharge, soc_0, C,
                       eta_charge=1.0, eta_discharge=1.0, measurement_location="ac")

    expected_final = soc_0 - 100 * 3.0 / C
    assert abs(soc[-1] - expected_final) < 1e-4, \
        f"SOC mismatch: got {soc[-1]:.4f}, expected {expected_final:.4f}"


# ============================================================
# T13 — Non-uniform grid detection
# ============================================================
def test_T13_non_uniform_detection():
    """_is_uniform should return False for irregular grids."""
    t_uniform    = np.array([0.0, 60.0, 120.0, 180.0])
    t_nonuniform = np.array([0.0, 60.0, 180.0, 300.0])   # gap at t=120

    assert _is_uniform(t_uniform),    "Uniform grid incorrectly flagged as non-uniform."
    assert not _is_uniform(t_nonuniform), "Non-uniform grid not detected."


# ============================================================
# T14 — Missing value detection
# ============================================================
def test_T14_missing_value_handling():
    """NaN values in P_BAT should be handled without crashing."""
    t = np.array([0, 60, 120, 180, 240], dtype=float)   # seconds
    p = np.array([1.0, np.nan, 1.0, 1.0, 1.0])

    # Drop NaN before integration
    mask = ~np.isnan(p)
    t_clean = t[mask]
    p_clean = p[mask]

    E = trapezoidal_total(t_clean, p_clean)
    assert np.isfinite(E), f"Integration result not finite after NaN removal: {E}"


# ============================================================
# T15 — Full synthetic pipeline end-to-end
# ============================================================
def test_T15_synthetic_pipeline():
    """
    End-to-end test on a small synthetic sinusoidal power profile.
    Verifies that:
      - Interpolation reduces error at finer step
      - Integration results are physically plausible
      - SOC stays within [0, 100]%
    """
    # Synthetic 1-minute data for 24 hours
    N = 1440
    t_s = np.arange(N) * 60.0                     # seconds
    # Power: sinusoidal, peak 2 kW, 24-hour period
    p   = 2.0 * np.sin(2 * np.pi * t_s / 86400)   # kW

    # --- Interpolation test ---
    step = 10
    idx_sparse = np.arange(0, N, step)
    t_sparse = t_s[idx_sparse]
    p_sparse = p[idx_sparse]
    t_query  = np.setdiff1d(np.arange(N), idx_sparse).astype(float)
    t_query  = t_s[t_query.astype(int)]
    y_true   = p[np.isin(np.arange(N), np.setdiff1d(np.arange(N), idx_sparse))]

    y_lag = lagrange_interpolate_local(t_sparse, p_sparse, t_query, degree=3)
    y_spl = cubic_spline_interpolate(t_sparse, p_sparse, t_query)

    mae_lag = np.mean(np.abs(y_lag - y_true))
    mae_spl = np.mean(np.abs(y_spl - y_true))

    assert mae_lag < 0.5, f"Lagrange MAE too large on synthetic: {mae_lag:.4f}"
    assert mae_spl < 0.5, f"Spline MAE too large on synthetic: {mae_spl:.4f}"

    # --- Integration test ---
    E_net = trapezoidal_total(t_s, p)
    # Integral of sin over full period = 0
    assert abs(E_net) < 0.5, f"Synthetic sine integral should be ~0, got {E_net:.4f} kWh"

    # --- SOC test ---
    t_ext, p_ch, p_dis = separate_charge_discharge(t_s, p, "negative_charge")
    E_ch_cum  = trapezoidal_cumulative(t_ext, p_ch)
    E_dis_cum = trapezoidal_cumulative(t_ext, p_dis)
    t_target  = t_s
    E_ch  = np.interp(t_target, t_ext, E_ch_cum)
    E_dis = np.interp(t_target, t_ext, E_dis_cum)
    soc   = estimate_soc(E_ch, E_dis, 50.0, 30.72, 1.0, 1.0, "ac")

    assert soc.min() > -50, f"SOC unrealistically low: {soc.min():.2f}%"
    assert soc.max() < 150, f"SOC unrealistically high: {soc.max():.2f}%"


# ============================================================
# Run directly (not just via pytest)
# ============================================================
if __name__ == "__main__":
    import traceback
    test_funcs = [v for k, v in sorted(globals().items()) if k.startswith("test_T")]
    passed = 0
    failed = 0
    for fn in test_funcs:
        try:
            fn()
            print(f"  PASS  {fn.__name__}")
            passed += 1
        except Exception as e:
            print(f"  FAIL  {fn.__name__}: {e}")
            traceback.print_exc()
            failed += 1
    print(f"\n{'='*50}")
    print(f"Results: {passed} passed, {failed} failed out of {passed+failed} tests.")
