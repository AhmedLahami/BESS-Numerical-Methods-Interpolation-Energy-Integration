"""
plotting.py
===========
Phase 9 — Publication-Quality Figures

Generates all required figures and saves them as PNG files.
Uses Matplotlib with a consistent dark-mode style for visual clarity.

Required figures:
  Fig 01 — Original battery power vs time (full dataset)
  Fig 02 — Original measurements vs Lagrange interpolation (5-min step)
  Fig 03 — Original measurements vs cubic spline (5-min step)
  Fig 04 — Comparison of interpolation errors
  Fig 05 — Charging and discharging power profiles (sample week)
  Fig 06 — Cumulative energy: trapezoidal vs Simpson (1-min)
  Fig 07 — Energy error vs temporal resolution (bar chart)
  Fig 08 — SOC reference vs SOC trapezoidal (ideal scenario)
  Fig 09 — SOC reference vs SOC Simpson (ideal scenario)
  Fig 10 — SOC estimation error over time
  Fig 11 — Comparison of all SOC variants (ideal scenario)
  Fig 12 — Monthly PV and battery statistics
  Fig 13 — SOC seasonal overview (all months)
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # Non-interactive backend for saving files
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------ #
#  Global style                                                        #
# ------------------------------------------------------------------ #

PALETTE = {
    "original":    "#4FC3F7",   # sky blue
    "lagrange":    "#FF8A65",   # orange
    "spline":      "#81C784",   # green
    "trapz":       "#CE93D8",   # lavender
    "simpson":     "#F48FB1",   # pink
    "soc_ref":     "#FFD54F",   # amber
    "soc_trapz":   "#64B5F6",   # blue
    "soc_simps":   "#EF9A9A",   # salmon
    "charge":      "#66BB6A",   # green
    "discharge":   "#EF5350",   # red
    "grid":        "#90A4AE",   # grey
}

FONT_FAMILY = "DejaVu Sans"

def _apply_style():
    plt.style.use("dark_background")
    plt.rcParams.update({
        "font.family":       FONT_FAMILY,
        "font.size":         11,
        "axes.titlesize":    13,
        "axes.labelsize":    11,
        "xtick.labelsize":   9,
        "ytick.labelsize":   9,
        "legend.fontsize":   9,
        "figure.dpi":        100,
        "axes.grid":         True,
        "grid.alpha":        0.25,
        "grid.linestyle":    "--",
        "lines.linewidth":   1.5,
    })


def _save(fig: plt.Figure, out_dir: Path, filename: str, dpi: int = 150):
    path = out_dir / filename
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    logger.info("Figure saved → %s", path)


# ------------------------------------------------------------------ #
#  Fig 01 — Full battery power profile                                #
# ------------------------------------------------------------------ #

def fig01_battery_power_full(df: pd.DataFrame, col_map: dict, out_dir: Path, dpi=150):
    _apply_style()
    time_col  = col_map["time"]
    p_bat_col = col_map["p_bat"]

    sub = df[[time_col, p_bat_col]].dropna()

    # Monthly mean for overlay
    sub["month"] = pd.to_datetime(sub[time_col]).dt.to_period("M")
    monthly_mean = sub.groupby("month")[p_bat_col].mean()

    fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=False)
    fig.patch.set_facecolor("#1A1A2E")
    for ax in axes:
        ax.set_facecolor("#16213E")

    # Top: full time series (downsampled for speed)
    step = max(1, len(sub) // 50000)
    sub_plot = sub.iloc[::step]
    axes[0].plot(pd.to_datetime(sub_plot[time_col]), sub_plot[p_bat_col],
                 color=PALETTE["original"], linewidth=0.6, alpha=0.85)
    axes[0].axhline(0, color="#607D8B", linewidth=0.8, linestyle=":")
    axes[0].set_title("Fig. 01 — Puissance batterie P_BAT (données originales, 2019)", pad=10)
    axes[0].set_ylabel("P_BAT (kW)")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[0].xaxis.set_major_locator(mdates.MonthLocator())
    # Shade positive/negative
    times_plot = pd.to_datetime(sub_plot[time_col]).values
    p_plot     = sub_plot[p_bat_col].values
    axes[0].fill_between(times_plot, 0, p_plot,
                         where=(p_plot > 0), color=PALETTE["discharge"], alpha=0.3,
                         label="Décharge (P > 0)")
    axes[0].fill_between(times_plot, 0, p_plot,
                         where=(p_plot < 0), color=PALETTE["charge"], alpha=0.3,
                         label="Charge (P < 0)")
    axes[0].legend(loc="upper right")

    # Bottom: monthly mean
    months_str = [str(m) for m in monthly_mean.index]
    colors_bar = [PALETTE["discharge"] if v >= 0 else PALETTE["charge"]
                  for v in monthly_mean.values]
    axes[1].bar(months_str, monthly_mean.values, color=colors_bar, alpha=0.85, edgecolor="#2D2D2D")
    axes[1].axhline(0, color="#607D8B", linewidth=0.8)
    axes[1].set_title("Puissance moyenne mensuelle P_BAT")
    axes[1].set_ylabel("P_BAT moyen (kW)")
    axes[1].set_xlabel("Mois")

    fig.tight_layout(pad=2.0)
    _save(fig, out_dir, "fig01_battery_power_full.png", dpi)


# ------------------------------------------------------------------ #
#  Fig 02 & 03 — Interpolation comparison (5-min step)               #
# ------------------------------------------------------------------ #

def fig02_lagrange_comparison(interp_data: dict, out_dir: Path, step: int = 5, dpi=150):
    _apply_style()
    data = interp_data.get(step)
    if data is None:
        logger.warning("No interpolation data for step=%d-min", step)
        return

    ts_ref    = pd.to_datetime(data["timestamps_ref"])
    ts_sparse = pd.to_datetime(data["timestamps_sparse"])
    ts_query  = pd.to_datetime(data["timestamps_query"])
    y_ref     = data["y_ref"]
    y_sparse  = data["y_sparse"]
    y_lag     = data["y_lagrange"]

    # Use first 1440 points (1 day) for readability
    n = min(1440, len(ts_ref))
    mask_query = ts_query < ts_ref[n]

    fig, axes = plt.subplots(2, 1, figsize=(16, 9))
    fig.patch.set_facecolor("#1A1A2E")
    for ax in axes:
        ax.set_facecolor("#16213E")

    axes[0].plot(ts_ref[:n], y_ref[:n], color=PALETTE["original"], lw=1.0,
                 label="Données originales (1 min)", zorder=2)
    axes[0].scatter(ts_sparse[ts_sparse < ts_ref[n]], y_sparse[ts_sparse < ts_ref[n]],
                    color=PALETTE["lagrange"], s=20, zorder=5,
                    label=f"Points retenus ({step} min)")
    axes[0].scatter(ts_query[mask_query], y_lag[mask_query],
                    color="#FFE082", s=8, alpha=0.7, zorder=4,
                    label="Interpolation Lagrange local (degré 3)")
    axes[0].set_title(f"Fig. 02 — Interpolation de Lagrange locale (degré 3, pas = {step} min)", pad=10)
    axes[0].set_ylabel("P_BAT (kW)")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[0].legend()

    # Error subplot
    errors = y_lag[mask_query] - y_ref[np.searchsorted(ts_ref, ts_query[mask_query])]
    axes[1].fill_between(ts_query[mask_query], errors, color=PALETTE["lagrange"], alpha=0.6)
    axes[1].axhline(0, color="#607D8B", lw=0.8)
    axes[1].set_title(f"Erreur d'interpolation Lagrange (MAE = {np.mean(np.abs(errors)):.4f} kW)")
    axes[1].set_ylabel("Erreur (kW)")
    axes[1].set_xlabel("Temps")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    fig.tight_layout(pad=2.0)
    _save(fig, out_dir, f"fig02_lagrange_{step}min.png", dpi)


def fig03_spline_comparison(interp_data: dict, out_dir: Path, step: int = 5, dpi=150):
    _apply_style()
    data = interp_data.get(step)
    if data is None:
        return

    ts_ref    = pd.to_datetime(data["timestamps_ref"])
    ts_sparse = pd.to_datetime(data["timestamps_sparse"])
    ts_query  = pd.to_datetime(data["timestamps_query"])
    y_ref     = data["y_ref"]
    y_sparse  = data["y_sparse"]
    y_spl     = data["y_spline"]

    n = min(1440, len(ts_ref))
    mask_query = ts_query < ts_ref[n]

    fig, axes = plt.subplots(2, 1, figsize=(16, 9))
    fig.patch.set_facecolor("#1A1A2E")
    for ax in axes:
        ax.set_facecolor("#16213E")

    axes[0].plot(ts_ref[:n], y_ref[:n], color=PALETTE["original"], lw=1.0,
                 label="Données originales (1 min)", zorder=2)
    axes[0].scatter(ts_sparse[ts_sparse < ts_ref[n]], y_sparse[ts_sparse < ts_ref[n]],
                    color=PALETTE["spline"], s=20, zorder=5,
                    label=f"Points retenus ({step} min)")
    axes[0].scatter(ts_query[mask_query], y_spl[mask_query],
                    color="#B2EBF2", s=8, alpha=0.7, zorder=4,
                    label="Interpolation spline cubique (CN naturelles)")
    axes[0].set_title(f"Fig. 03 — Interpolation spline cubique (pas = {step} min)", pad=10)
    axes[0].set_ylabel("P_BAT (kW)")
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
    axes[0].legend()

    errors = y_spl[mask_query] - y_ref[np.searchsorted(ts_ref, ts_query[mask_query])]
    axes[1].fill_between(ts_query[mask_query], errors, color=PALETTE["spline"], alpha=0.6)
    axes[1].axhline(0, color="#607D8B", lw=0.8)
    axes[1].set_title(f"Erreur d'interpolation Spline (MAE = {np.mean(np.abs(errors)):.4f} kW)")
    axes[1].set_ylabel("Erreur (kW)")
    axes[1].set_xlabel("Temps")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))

    fig.tight_layout(pad=2.0)
    _save(fig, out_dir, f"fig03_spline_{step}min.png", dpi)


# ------------------------------------------------------------------ #
#  Fig 04 — Error comparison between methods                         #
# ------------------------------------------------------------------ #

def fig04_interpolation_error_comparison(results_df: pd.DataFrame, out_dir: Path, dpi=150):
    _apply_style()
    fig, axes = plt.subplots(1, 3, figsize=(16, 6))
    fig.patch.set_facecolor("#1A1A2E")
    for ax in axes:
        ax.set_facecolor("#16213E")

    metrics = ["MAE", "RMSE", "MaxAE"]
    titles  = ["MAE (kW)", "RMSE (kW)", "Erreur max (kW)"]

    steps   = sorted(results_df["step_min"].unique())
    x       = np.arange(len(steps))
    w       = 0.35

    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        lag_vals = [results_df[(results_df["method"] == "Lagrange") &
                               (results_df["step_min"] == s)][metric].values[0]
                    for s in steps]
        spl_vals = [results_df[(results_df["method"] == "CubicSpline") &
                               (results_df["step_min"] == s)][metric].values[0]
                    for s in steps]

        axes[idx].bar(x - w/2, lag_vals, w, label="Lagrange", color=PALETTE["lagrange"], alpha=0.85)
        axes[idx].bar(x + w/2, spl_vals, w, label="Spline cubique", color=PALETTE["spline"], alpha=0.85)
        axes[idx].set_title(f"Fig. 04 — {title}")
        axes[idx].set_ylabel(title)
        axes[idx].set_xlabel("Pas d'échantillonnage (min)")
        axes[idx].set_xticks(x)
        axes[idx].set_xticklabels([f"{s} min" for s in steps])
        axes[idx].legend()

    fig.suptitle("Comparaison des erreurs d'interpolation : Lagrange vs Spline cubique", y=1.02)
    fig.tight_layout(pad=2.0)
    _save(fig, out_dir, "fig04_interpolation_error_comparison.png", dpi)


# ------------------------------------------------------------------ #
#  Fig 05 — Charge/discharge profiles                                 #
# ------------------------------------------------------------------ #

def fig05_charge_discharge_profiles(df: pd.DataFrame, col_map: dict, out_dir: Path, dpi=150):
    _apply_style()
    time_col  = col_map["time"]
    p_bat_col = col_map["p_bat"]
    p_pv_col  = col_map.get("p_pv", "P_PV")
    load_col  = col_map.get("load", "LOAD")

    # Use one representative week: July 1–7
    sub = df.copy()
    sub[time_col] = pd.to_datetime(sub[time_col])
    mask = (sub[time_col] >= "2019-07-01") & (sub[time_col] < "2019-07-08")
    sub  = sub[mask].dropna(subset=[time_col, p_bat_col])

    p  = sub[p_bat_col].values
    ts = sub[time_col].values

    p_dis = np.where(p > 0, p, 0)
    p_ch  = np.where(p < 0, -p, 0)

    fig, axes = plt.subplots(3, 1, figsize=(16, 11), sharex=True)
    fig.patch.set_facecolor("#1A1A2E")
    for ax in axes:
        ax.set_facecolor("#16213E")

    # PV and Load
    if p_pv_col in sub.columns and load_col in sub.columns:
        axes[0].fill_between(ts, sub[p_pv_col].values, color="#FFD54F", alpha=0.6, label="P_PV (kW)")
        axes[0].plot(ts, sub[load_col].values, color="#EF9A9A", lw=1.2, label="Charge (kW)")
        axes[0].set_ylabel("Puissance (kW)")
        axes[0].set_title("PV et consommation — Semaine du 1er juillet 2019")
        axes[0].legend()

    # Battery power
    axes[1].fill_between(ts, 0, p_dis, color=PALETTE["discharge"], alpha=0.75, label="Décharge")
    axes[1].fill_between(ts, 0, -p_ch, color=PALETTE["charge"],    alpha=0.75, label="Charge")
    axes[1].axhline(0, color="#607D8B", lw=0.8)
    axes[1].set_ylabel("P_BAT (kW)")
    axes[1].set_title("Fig. 05 — Profil charge/décharge batterie")
    axes[1].legend()

    # Cumulative energy
    dt_h = np.diff((sub[time_col] - sub[time_col].iloc[0]).dt.total_seconds().values) / 3600.0
    E_dis_cumul = np.concatenate(([0], np.cumsum(p_dis[:-1] * dt_h)))
    E_ch_cumul  = np.concatenate(([0], np.cumsum(p_ch[:-1]  * dt_h)))
    axes[2].plot(ts, E_dis_cumul, color=PALETTE["discharge"], lw=1.4, label="Énergie décharge (kWh)")
    axes[2].plot(ts, E_ch_cumul,  color=PALETTE["charge"],    lw=1.4, label="Énergie charge (kWh)")
    axes[2].set_ylabel("Énergie cumulée (kWh)")
    axes[2].set_xlabel("Temps")
    axes[2].set_title("Énergie cumulée charge/décharge")
    axes[2].legend()
    axes[2].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m %H:%M"))
    axes[2].xaxis.set_major_locator(mdates.DayLocator())
    plt.setp(axes[2].xaxis.get_majorticklabels(), rotation=20)

    fig.tight_layout(pad=2.0)
    _save(fig, out_dir, "fig05_charge_discharge_profiles.png", dpi)


# ------------------------------------------------------------------ #
#  Fig 06 — Cumulative energy: Trapz vs Simpson                      #
# ------------------------------------------------------------------ #

def fig06_cumulative_energy(cumul_data: dict, out_dir: Path, resolution: int = 1, dpi=150):
    _apply_style()
    data = cumul_data.get(resolution)
    if data is None:
        return

    ts = pd.to_datetime(data["timestamps"])
    E_tr = data["E_trapz_cum"]
    E_si = data["E_simp_cum"]

    # Align lengths (Simpson may differ by 1 point)
    n = min(len(ts), len(E_tr), len(E_si))
    ts, E_tr, E_si = ts[:n], E_tr[:n], E_si[:n]

    fig, axes = plt.subplots(2, 1, figsize=(16, 9))
    fig.patch.set_facecolor("#1A1A2E")
    for ax in axes:
        ax.set_facecolor("#16213E")

    axes[0].plot(ts, E_tr, color=PALETTE["trapz"],   lw=1.5, label="Méthode Trapézoïdale")
    axes[0].plot(ts, E_si, color=PALETTE["simpson"],  lw=1.5, linestyle="--", label="Méthode de Simpson")
    axes[0].set_title(f"Fig. 06 — Énergie cumulée nette batterie (résolution {resolution} min)", pad=10)
    axes[0].set_ylabel("Énergie nette cumulée (kWh)")
    axes[0].legend()
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[0].xaxis.set_major_locator(mdates.MonthLocator())

    diff = E_si[:n] - E_tr[:n]
    axes[1].plot(ts, diff, color="#FFAB40", lw=1.0)
    axes[1].axhline(0, color="#607D8B", lw=0.8)
    axes[1].set_title("Différence Simps − Trapz (kWh)")
    axes[1].set_ylabel("Différence (kWh)")
    axes[1].set_xlabel("Temps")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[1].xaxis.set_major_locator(mdates.MonthLocator())

    fig.tight_layout(pad=2.0)
    _save(fig, out_dir, f"fig06_cumulative_energy_{resolution}min.png", dpi)


# ------------------------------------------------------------------ #
#  Fig 07 — Energy error vs resolution                               #
# ------------------------------------------------------------------ #

def fig07_energy_error_vs_resolution(results_df: pd.DataFrame, out_dir: Path, dpi=150):
    _apply_style()
    sub = results_df[results_df["resolution_min"] > 1].copy()
    if sub.empty:
        logger.warning("No data for fig07 (need resolution > 1 min).")
        return

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    fig.patch.set_facecolor("#1A1A2E")
    for ax in axes:
        ax.set_facecolor("#16213E")

    for method, color, ls in [("Trapezoidal", PALETTE["trapz"], "-o"),
                               ("Simpson",     PALETTE["simpson"], "-s")]:
        m_data = sub[sub["method"] == method]
        axes[0].plot(m_data["resolution_min"], m_data["rel_error_vs_ref_pct"],
                     ls, color=color, label=method, markersize=8)
        axes[1].plot(m_data["resolution_min"], m_data["E_net_kWh"],
                     ls, color=color, label=method, markersize=8)

    axes[0].set_title("Fig. 07a — Erreur relative énergie vs résolution")
    axes[0].set_xlabel("Résolution (min)")
    axes[0].set_ylabel("Erreur relative / référence 1 min (%)")
    axes[0].legend()

    axes[1].set_title("Fig. 07b — Énergie nette totale vs résolution")
    axes[1].set_xlabel("Résolution (min)")
    axes[1].set_ylabel("Énergie nette totale (kWh)")
    axes[1].legend()

    fig.tight_layout(pad=2.0)
    _save(fig, out_dir, "fig07_energy_error_vs_resolution.png", dpi)


# ------------------------------------------------------------------ #
#  Fig 08–10 — SOC comparison                                         #
# ------------------------------------------------------------------ #

def _plot_soc_pair(soc_df, time_col, soc_ref_col, soc_est_col,
                   title, fig_num, filename, out_dir, dpi):
    _apply_style()
    sub = soc_df[[time_col, soc_ref_col, soc_est_col]].dropna()
    ts  = pd.to_datetime(sub[time_col])

    # Downsample for speed
    step = max(1, len(sub) // 50000)
    sub  = sub.iloc[::step]
    ts   = ts.iloc[::step]

    fig, axes = plt.subplots(2, 1, figsize=(16, 9), sharex=True)
    fig.patch.set_facecolor("#1A1A2E")
    for ax in axes:
        ax.set_facecolor("#16213E")

    axes[0].plot(ts, sub[soc_ref_col], color=PALETTE["soc_ref"],  lw=1.0, label="SOC_REAL (référence)")
    axes[0].plot(ts, sub[soc_est_col], color=PALETTE["soc_trapz"], lw=1.0, linestyle="--", label=soc_est_col)
    axes[0].set_title(f"Fig. {fig_num:02d} — {title}", pad=10)
    axes[0].set_ylabel("SOC (%)")
    axes[0].set_ylim(0, 110)
    axes[0].legend()
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[0].xaxis.set_major_locator(mdates.MonthLocator())

    err = sub[soc_est_col].values - sub[soc_ref_col].values
    mae = np.nanmean(np.abs(err))
    axes[1].fill_between(ts, err, color="#FF7043", alpha=0.6)
    axes[1].axhline(0, color="#607D8B", lw=0.8)
    axes[1].set_title(f"Erreur SOC (MAE = {mae:.4f}%)")
    axes[1].set_ylabel("Erreur (%)")
    axes[1].set_xlabel("Temps")
    axes[1].xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    axes[1].xaxis.set_major_locator(mdates.MonthLocator())

    fig.tight_layout(pad=2.0)
    _save(fig, out_dir, filename, dpi)


def fig08_soc_trapz(soc_df: pd.DataFrame, out_dir: Path, dpi=150):
    _plot_soc_pair(
        soc_df, "time", "SOC_REAL", "SOC_Trapz_orig_ideal",
        "SOC référence vs SOC estimé — Méthode Trapézoïdale (η=1)",
        8, "fig08_soc_trapz_ideal.png", out_dir, dpi
    )


def fig09_soc_simpson(soc_df: pd.DataFrame, out_dir: Path, dpi=150):
    _plot_soc_pair(
        soc_df, "time", "SOC_REAL", "SOC_Simps_orig_ideal",
        "SOC référence vs SOC estimé — Méthode de Simpson (η=1)",
        9, "fig09_soc_simpson_ideal.png", out_dir, dpi
    )


def fig10_soc_error_over_time(soc_df: pd.DataFrame, out_dir: Path, dpi=150):
    _apply_style()
    fig, ax = plt.subplots(figsize=(16, 6))
    fig.patch.set_facecolor("#1A1A2E")
    ax.set_facecolor("#16213E")

    soc_ref = soc_df["SOC_REAL"].values
    ts      = pd.to_datetime(soc_df["time"])

    colors  = {
        "SOC_Trapz_orig_ideal":  PALETTE["trapz"],
        "SOC_Simps_orig_ideal":  PALETTE["simpson"],
        "SOC_Trapz_orig_realistic": "#64FFDA",
        "SOC_Simps_orig_realistic": "#FF80AB",
    }
    labels = {
        "SOC_Trapz_orig_ideal":     "Trapz (η=1)",
        "SOC_Simps_orig_ideal":     "Simpson (η=1)",
        "SOC_Trapz_orig_realistic": "Trapz (η=0.95)",
        "SOC_Simps_orig_realistic": "Simpson (η=0.95)",
    }

    step = max(1, len(soc_df) // 50000)

    for col, color in colors.items():
        if col not in soc_df.columns:
            continue
        err = soc_df[col].values - soc_ref
        ax.plot(ts.iloc[::step], err[::step], color=color, lw=0.9, label=labels[col])

    ax.axhline(0, color="#607D8B", lw=0.8)
    ax.set_title("Fig. 10 — Erreur d'estimation SOC dans le temps (toutes variantes)", pad=10)
    ax.set_ylabel("Erreur SOC (%)")
    ax.set_xlabel("Temps")
    ax.legend()
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())

    fig.tight_layout(pad=2.0)
    _save(fig, out_dir, "fig10_soc_error_over_time.png", dpi)


def fig11_soc_all_variants(soc_df: pd.DataFrame, out_dir: Path, dpi=150):
    _apply_style()
    fig, ax = plt.subplots(figsize=(16, 7))
    fig.patch.set_facecolor("#1A1A2E")
    ax.set_facecolor("#16213E")

    ts   = pd.to_datetime(soc_df["time"])
    step = max(1, len(soc_df) // 30000)

    # Reference
    ax.plot(ts.iloc[::step], soc_df["SOC_REAL"].iloc[::step],
            color=PALETTE["soc_ref"], lw=2.0, zorder=10, label="SOC_REAL (référence)")

    variant_colors = [
        ("SOC_Trapz_orig_ideal",    PALETTE["trapz"],   "Trapz orig (η=1)"),
        ("SOC_Simps_orig_ideal",    PALETTE["simpson"],  "Simpson orig (η=1)"),
        ("SOC_Trapz_Lagrange_ideal","#FF8A65",           "Trapz + Lagrange (η=1)"),
        ("SOC_Trapz_Spline_ideal",  "#81C784",           "Trapz + Spline (η=1)"),
        ("SOC_Simps_Lagrange_ideal","#CE93D8",           "Simpson + Lagrange (η=1)"),
        ("SOC_Simps_Spline_ideal",  "#F48FB1",           "Simpson + Spline (η=1)"),
    ]
    for col, color, label in variant_colors:
        if col not in soc_df.columns:
            continue
        ax.plot(ts.iloc[::step], soc_df[col].iloc[::step],
                color=color, lw=1.0, alpha=0.8, linestyle="--", label=label)

    ax.set_title("Fig. 11 — Comparaison de toutes les estimations SOC (scénario idéal, η=1)", pad=10)
    ax.set_ylabel("SOC (%)")
    ax.set_xlabel("Temps")
    ax.set_ylim(0, 110)
    ax.legend(loc="upper right", fontsize=8)
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%b"))
    ax.xaxis.set_major_locator(mdates.MonthLocator())

    fig.tight_layout(pad=2.0)
    _save(fig, out_dir, "fig11_soc_all_variants.png", dpi)


# ------------------------------------------------------------------ #
#  Fig 12 — Monthly PV/Battery statistics                             #
# ------------------------------------------------------------------ #

def fig12_monthly_statistics(df: pd.DataFrame, col_map: dict, out_dir: Path, dpi=150):
    _apply_style()
    time_col  = col_map["time"]
    p_bat_col = col_map["p_bat"]
    p_pv_col  = col_map.get("p_pv", "P_PV")
    soc_col   = col_map["soc_real"]

    sub = df[[time_col, p_bat_col, p_pv_col, soc_col]].copy()
    sub[time_col] = pd.to_datetime(sub[time_col])
    sub["month"]  = sub[time_col].dt.to_period("M").astype(str)

    monthly = sub.groupby("month").agg(
        P_BAT_mean    = (p_bat_col, "mean"),
        P_BAT_std     = (p_bat_col, "std"),
        P_PV_max      = (p_pv_col,  "max"),
        P_PV_mean     = (p_pv_col,  "mean"),
        SOC_mean      = (soc_col,   "mean"),
        SOC_std       = (soc_col,   "std"),
    ).reset_index()

    fig, axes = plt.subplots(3, 1, figsize=(14, 12), sharex=True)
    fig.patch.set_facecolor("#1A1A2E")
    for ax in axes:
        ax.set_facecolor("#16213E")

    x = np.arange(len(monthly))
    months = monthly["month"].tolist()

    axes[0].bar(x, monthly["P_PV_mean"], color="#FFD54F", alpha=0.8, label="P_PV moyen (kW)")
    axes[0].bar(x, monthly["P_PV_max"],  color="#FF8F00", alpha=0.4, label="P_PV max (kW)")
    axes[0].set_title("Fig. 12 — Statistiques mensuelles PV, Batterie et SOC")
    axes[0].set_ylabel("Puissance PV (kW)")
    axes[0].legend()

    axes[1].bar(x, monthly["P_BAT_mean"],
                color=[PALETTE["discharge"] if v >= 0 else PALETTE["charge"]
                       for v in monthly["P_BAT_mean"]], alpha=0.85, label="P_BAT moyen (kW)")
    axes[1].errorbar(x, monthly["P_BAT_mean"], monthly["P_BAT_std"],
                     fmt="none", color="#ECEFF1", capsize=4, alpha=0.6)
    axes[1].axhline(0, color="#607D8B", lw=0.8)
    axes[1].set_ylabel("P_BAT moyen (kW)")
    axes[1].legend()

    axes[2].plot(x, monthly["SOC_mean"], "-o", color=PALETTE["soc_ref"], lw=1.8, label="SOC moyen (%)")
    axes[2].fill_between(x,
                          monthly["SOC_mean"] - monthly["SOC_std"],
                          monthly["SOC_mean"] + monthly["SOC_std"],
                          color=PALETTE["soc_ref"], alpha=0.2, label="±1σ SOC")
    axes[2].set_ylabel("SOC moyen (%)")
    axes[2].set_xlabel("Mois")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(months, rotation=30)
    axes[2].legend()

    fig.tight_layout(pad=2.0)
    _save(fig, out_dir, "fig12_monthly_statistics.png", dpi)


# ------------------------------------------------------------------ #
#  Fig 13 — SOC seasonal overview                                     #
# ------------------------------------------------------------------ #

def fig13_soc_seasonal_overview(df: pd.DataFrame, col_map: dict, out_dir: Path, dpi=150):
    _apply_style()
    time_col = col_map["time"]
    soc_col  = col_map["soc_real"]

    sub = df[[time_col, soc_col]].dropna().copy()
    sub[time_col] = pd.to_datetime(sub[time_col])
    sub["hour"]   = sub[time_col].dt.hour
    sub["month"]  = sub[time_col].dt.month

    pivot = sub.groupby(["month", "hour"])[soc_col].mean().unstack("hour")

    fig, ax = plt.subplots(figsize=(16, 7))
    fig.patch.set_facecolor("#1A1A2E")
    ax.set_facecolor("#16213E")

    im = ax.imshow(pivot.values, aspect="auto", cmap="plasma",
                   vmin=0, vmax=100, origin="upper")
    cbar = fig.colorbar(im, ax=ax, pad=0.02)
    cbar.set_label("SOC moyen (%)", color="white")
    cbar.ax.yaxis.set_tick_params(color="white")
    plt.setp(cbar.ax.yaxis.get_ticklabels(), color="white")

    month_labels = ["Fév", "Mar", "Avr", "Mai", "Jun",
                    "Jul", "Aoû", "Sep", "Oct", "Nov", "Déc"]
    ax.set_yticks(range(len(pivot)))
    ax.set_yticklabels(month_labels[:len(pivot)])
    ax.set_xticks(range(0, 24, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 24, 2)], rotation=30)
    ax.set_title("Fig. 13 — SOC moyen horaire par mois (heatmap saisonnière)", pad=10)
    ax.set_xlabel("Heure de la journée")
    ax.set_ylabel("Mois")

    fig.tight_layout(pad=2.0)
    _save(fig, out_dir, "fig13_soc_seasonal_heatmap.png", dpi)


# ------------------------------------------------------------------ #
#  Master function                                                    #
# ------------------------------------------------------------------ #

def generate_all_figures(
    df:           pd.DataFrame,
    col_map:      dict,
    config:       dict,
    interp_data:  dict,
    interp_results: pd.DataFrame,
    integr_results: pd.DataFrame,
    cumul_data:   dict,
    soc_df:       pd.DataFrame,
) -> None:
    """Generate and save all required figures."""
    out_dir = Path(config["output"]["figures_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    dpi = config["output"].get("figure_dpi", 150)

    logger.info("Generating figures...")

    fig01_battery_power_full(df, col_map, out_dir, dpi)
    fig02_lagrange_comparison(interp_data, out_dir, step=5, dpi=dpi)
    fig03_spline_comparison(interp_data, out_dir, step=5, dpi=dpi)
    fig04_interpolation_error_comparison(interp_results, out_dir, dpi)
    fig05_charge_discharge_profiles(df, col_map, out_dir, dpi)
    fig06_cumulative_energy(cumul_data, out_dir, resolution=1, dpi=dpi)
    fig07_energy_error_vs_resolution(integr_results, out_dir, dpi)
    fig08_soc_trapz(soc_df, out_dir, dpi)
    fig09_soc_simpson(soc_df, out_dir, dpi)
    fig10_soc_error_over_time(soc_df, out_dir, dpi)
    fig11_soc_all_variants(soc_df, out_dir, dpi)
    fig12_monthly_statistics(df, col_map, out_dir, dpi)
    fig13_soc_seasonal_overview(df, col_map, out_dir, dpi)

    logger.info("All figures saved to %s", out_dir)
