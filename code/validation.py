"""
validation.py
=============
Phase 8 — Validation and Error Analysis

Provides utility functions for computing and formatting error metrics.
Also produces the final consolidated comparison tables.
"""

import logging
from pathlib import Path

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


def error_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    """
    Compute MAE, RMSE, MBE, MaxAE between true and predicted arrays.
    NaN values are ignored.

    Parameters
    ----------
    y_true : reference values
    y_pred : estimated values

    Returns
    -------
    dict with keys: n, MAE, RMSE, MBE, MaxAE
    """
    mask = ~(np.isnan(y_true) | np.isnan(y_pred))
    y_t  = y_true[mask]
    y_p  = y_pred[mask]
    if len(y_t) == 0:
        return {"n": 0, "MAE": np.nan, "RMSE": np.nan, "MBE": np.nan, "MaxAE": np.nan}
    err  = y_p - y_t
    return {
        "n":     len(y_t),
        "MAE":   float(np.mean(np.abs(err))),
        "RMSE":  float(np.sqrt(np.mean(err ** 2))),
        "MBE":   float(np.mean(err)),
        "MaxAE": float(np.max(np.abs(err))),
    }


def build_interpolation_comparison_table(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Format the interpolation experiment results for export.
    """
    cols_rename = {
        "step_min":  "Pas d'échantillonnage (min)",
        "method":    "Méthode",
        "MAE":       "MAE (kW)",
        "RMSE":      "RMSE (kW)",
        "MaxAE":     "Erreur max (kW)",
        "MBE":       "Biais moyen (kW)",
        "time_s":    "Temps calcul (s)",
    }
    out = results_df.rename(columns=cols_rename)
    out = out[[c for c in cols_rename.values() if c in out.columns]]
    return out


def build_integration_comparison_table(results_df: pd.DataFrame) -> pd.DataFrame:
    """
    Format the integration experiment results for export.
    """
    cols_rename = {
        "resolution_min":        "Résolution (min)",
        "method":                "Méthode",
        "E_net_kWh":             "Énergie nette (kWh)",
        "E_charge_kWh":          "Énergie charge (kWh)",
        "E_discharge_kWh":       "Énergie décharge (kWh)",
        "diff_vs_simpson_kWh":   "Diff. Trapz-Simpson (kWh)",
        "rel_error_vs_ref_pct":  "Erreur relative / réf. (%)",
        "computation_time_s":    "Temps calcul (s)",
    }
    out = results_df.rename(columns=cols_rename)
    out = out[[c for c in cols_rename.values() if c in out.columns]]
    return out


def build_soc_comparison_table(soc_metrics: pd.DataFrame) -> pd.DataFrame:
    """
    Format the SOC error metrics for export.
    """
    cols_rename = {
        "variant":     "Variante",
        "scenario":    "Scénario efficacité",
        "MAE_pct":     "MAE (%)",
        "RMSE_pct":    "RMSE (%)",
        "MBE_pct":     "Biais moyen (%)",
        "MaxAE_pct":   "Erreur max (%)",
        "SOC_max_pct": "SOC max estimé (%)",
        "SOC_min_pct": "SOC min estimé (%)",
        "n_above_100": "Dépassements > 100%",
        "n_below_0":   "Dépassements < 0%",
    }
    out = soc_metrics.rename(columns=cols_rename)
    return out


def build_assumptions_table() -> pd.DataFrame:
    """Return a table of all model assumptions and their status."""
    rows = [
        {
            "Paramètre":          "Convention signe P_BAT",
            "Valeur utilisée":    "P_BAT < 0 = charge, P_BAT > 0 = décharge",
            "Source":             "Inférence depuis profil SOC_REAL",
            "Statut":             "Hypothèse documentée",
        },
        {
            "Paramètre":          "Point de mesure",
            "Valeur utilisée":    "Interface AC (côté réseau)",
            "Source":             "Hypothèse EMS simulation",
            "Statut":             "Non confirmé — à vérifier",
        },
        {
            "Paramètre":          "Capacité nominale",
            "Valeur utilisée":    "30.72 kWh (lu depuis ESS_MAX)",
            "Source":             "Colonne ESS_MAX, 1ère ligne de chaque jour",
            "Statut":             "Validé par données",
        },
        {
            "Paramètre":          "Rendement charge (scénario idéal)",
            "Valeur utilisée":    "η_c = 1.00",
            "Source":             "Hypothèse pour isolation des méthodes numériques",
            "Statut":             "Hypothèse documentée",
        },
        {
            "Paramètre":          "Rendement décharge (scénario idéal)",
            "Valeur utilisée":    "η_d = 1.00",
            "Source":             "Hypothèse pour isolation des méthodes numériques",
            "Statut":             "Hypothèse documentée",
        },
        {
            "Paramètre":          "Rendement charge (scénario réaliste)",
            "Valeur utilisée":    "η_c = 0.95",
            "Source":             "Valeur typique Li-ion — analyse de sensibilité",
            "Statut":             "Hypothèse documentée",
        },
        {
            "Paramètre":          "Rendement décharge (scénario réaliste)",
            "Valeur utilisée":    "η_d = 0.95",
            "Source":             "Valeur typique Li-ion — analyse de sensibilité",
            "Statut":             "Hypothèse documentée",
        },
        {
            "Paramètre":          "SOC_REAL",
            "Valeur utilisée":    "Référence de comparaison",
            "Source":             "Calculé par le modèle EMS (simulation)",
            "Statut":             "Référence simulation, non mesure physique",
        },
        {
            "Paramètre":          "Résolution temporelle de base",
            "Valeur utilisée":    "1 minute",
            "Source":             "Observé dans les données CSV",
            "Statut":             "Validé par données",
        },
        {
            "Paramètre":          "Période d'analyse",
            "Valeur utilisée":    "13 février — 31 décembre 2019",
            "Source":             "Étendue complète du jeu de données",
            "Statut":             "Validé par données",
        },
    ]
    return pd.DataFrame(rows)


def save_all_tables(
    inventory_df:       pd.DataFrame,
    quality_df:         pd.DataFrame,
    interp_results:     pd.DataFrame,
    integr_results:     pd.DataFrame,
    soc_df:             pd.DataFrame,
    soc_metrics_df:     pd.DataFrame,
    out_dir:            Path
) -> None:
    """
    Save all comparison tables to CSV and a consolidated Excel workbook.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    tables = {
        "inventaire_dataset":          inventory_df,
        "qualite_donnees":             quality_df,
        "comparaison_interpolation":   build_interpolation_comparison_table(interp_results),
        "comparaison_integration":     build_integration_comparison_table(integr_results),
        "estimation_soc":              soc_df.head(10000),   # sample for readability
        "metriques_erreur_soc":        build_soc_comparison_table(soc_metrics_df),
        "hypotheses_modele":           build_assumptions_table(),
    }

    # Save individual CSVs
    for name, df in tables.items():
        path = out_dir / f"{name}.csv"
        df.to_csv(path, index=False, float_format="%.6f")
        logger.info("Table saved → %s", path)

    # Save Excel workbook
    xl_path = out_dir / "BESS_resultats_complets.xlsx"
    with pd.ExcelWriter(xl_path, engine="openpyxl") as writer:
        for sheet_name, df in tables.items():
            # Excel sheet name max 31 chars
            safe_name = sheet_name[:31]
            df.to_excel(writer, sheet_name=safe_name, index=False)
    logger.info("Excel workbook saved → %s", xl_path)
