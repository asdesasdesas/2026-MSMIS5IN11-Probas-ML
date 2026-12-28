# documenter le rôle de ce module ou de cette méthode
"""Analyse des faux positifs : où et pourquoi le modèle alerte à tort ?"""
# importer annotations depuis __future__
from __future__ import annotations

# importer numpy
import numpy as np
# importer pandas
import pandas as pd

# importer signals, time_col, vitals depuis config
from .config import SIGNALS, TIME_COL, VITALS
# importer utilitycontext depuis utility
from .utility import UtilityContext


# définir false_positive_table : compare les heures en fausse alerte (patients non septiques) aux heures sans alerte
def false_positive_table(df_split: pd.DataFrame, X_split: pd.DataFrame, ctx: UtilityContext, preds) -> dict:
    """Compare les heures en fausse alerte (patients non septiques) aux heures sans alerte."""
    preds = np.asarray(preds, dtype=bool)
    nonseptic = ~np.isfinite(ctx.onset)
    fp = preds & nonseptic
    tn = (~preds) & nonseptic
    cols = [c for c in VITALS if c != "EtCO2"] + ["Lactate", "WBC", "Creatinine", "sirs_count", "shock_index"]
    cmp_rows = []
    for c in cols:
        if c in X_split:
            cmp_rows.append({"variable": c,
                             "moyenne_fausse_alerte": float(np.nanmean(X_split.loc[fp, c])) if fp.any() else np.nan,
                             "moyenne_sans_alerte": float(np.nanmean(X_split.loc[tn, c])) if tn.any() else np.nan})
    meas_rate = df_split[SIGNALS].notna().mean(axis=1).to_numpy()
    stay_bins = pd.cut(df_split[TIME_COL], [0, 24, 48, 96, 1e9], labels=["<24h", "24-48h", "48-96h", ">96h"])
    by_stay = (pd.DataFrame({"bin": stay_bins.to_numpy(), "fp": fp, "n": nonseptic})
               .query("n").groupby("bin", observed=True)["fp"].mean().rename("taux_fausse_alerte_par_heure"))
    pat = (pd.DataFrame({"pid": ctx.patient_id[fp]}).value_counts().rename("heures_en_alerte").reset_index().head(20))
    return {
        "n_false_alert_hours": int(fp.sum()),
        "share_hours_among_nonseptic": float(fp.sum() / max(nonseptic.sum(), 1)),
        "mean_measurement_rate_fp": float(meas_rate[fp].mean()) if fp.any() else float("nan"),
        "mean_measurement_rate_tn": float(meas_rate[tn].mean()) if tn.any() else float("nan"),
        "by_stay_duration": {str(k): float(v) for k, v in by_stay.items()},
        "variable_comparison": cmp_rows,
        "top_patients": pat.to_dict(orient="records"),
    }


# définir error_table : compare les séjours septiques détectés ou manqués et les alertes hors fenêtre
def error_table(df_split, X_split, ctx, preds):
    """Compare les séjours septiques détectés ou manqués et les alertes hors fenêtre.

    Description, non causalité : seules les mesures observées sont résumées ici.
    """
    from .config import DT_EARLY, DT_LATE
    preds = np.asarray(preds, dtype=bool)
    septic = np.isfinite(ctx.onset[ctx.starts])
    rel = ctx.t - ctx.onset
    window = (rel >= DT_EARLY) & (rel <= DT_LATE)
    hit = np.add.reduceat((preds & window).astype(int), ctx.starts) > 0
    rows = []
    for name, patients in [('sepsis_detectes', septic & hit), ('sepsis_manques', septic & ~hit),
                           ('non_septiques_alertes', ~septic & (np.add.reduceat(preds.astype(int),ctx.starts)>0)),
                           ('non_septiques_non_alertes', ~septic & (np.add.reduceat(preds.astype(int),ctx.starts)==0))]:
        mask = patients[ctx.patient_index]
        rows.append({'groupe': name, 'patients': int(patients.sum()), 'heures': int(mask.sum()),
                     'taux_mesures_observees': float(df_split.loc[mask,SIGNALS].notna().mean().mean()) if mask.any() else float('nan'),
                     'duree_mediane_h': float(np.median((ctx.ends-ctx.starts)[patients])) if patients.any() else float('nan')})
    return {'groups': rows,
            'alerts_hours_before_window': int((preds & np.isfinite(ctx.onset) & (rel < DT_EARLY)).sum()),
            'alerts_hours_after_window': int((preds & np.isfinite(ctx.onset) & (rel > DT_LATE)).sum())}
