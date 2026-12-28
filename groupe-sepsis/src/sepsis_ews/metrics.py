# documenter le rôle de ce module ou de cette méthode
"""Métriques : AUROC/AUPRC, utilité, anticipation, charge d'alertes, incertitude (bootstrap patients)."""
# importer annotations depuis __future__
from __future__ import annotations

# importer numpy
import numpy as np
# importer average_precision_score, roc_auc_score depuis sklearn metrics
from sklearn.metrics import average_precision_score, roc_auc_score

# importer dt_early, dt_late depuis config
from .config import DT_EARLY, DT_LATE
# importer utilitycontext depuis utility
from .utility import UtilityContext


# définir count_episodes : regroupe les alertes horaires en « épisodes » (nouvel épisode si ≥ cooldown_h heures sans alerte)
def count_episodes(ctx: UtilityContext, preds, cooldown_h: int = 6) -> tuple[int, np.ndarray]:
    
    """Regroupe les alertes horaires en « épisodes » (nouvel épisode si ≥ cooldown_h heures sans alerte)."""
  
    if cooldown_h < 1:
  
        raise ValueError("cooldown_h doit être positif")
    
    preds = np.asarray(preds, dtype=bool)
    # définir ai : récupérer les indices satisfaisant le masque
    ai = np.flatnonzero(preds)
    # définir nombre de patients : appeler len avec les paramètres indiqués
    n_pat = len(ctx.starts)
    # vérifier la condition len(ai) == 0 avant d’exécuter ce bloc
    if len(ai) == 0:
       
        return 0, np.zeros(n_pat, dtype=int)
  
    pidx = ctx.patient_index[ai]

    new = np.ones(len(ai), dtype=bool)
   
    new[1:] = (pidx[1:] != pidx[:-1]) | ((ai[1:] - ai[:-1]) > cooldown_h)
 
    per_patient = np.bincount(pidx[new], minlength=n_pat)
  
    return int(new.sum()), per_patient


# définir alert_metrics : anticipation et charge d'alertes (niveau patient)
def alert_metrics(ctx: UtilityContext, preds, cooldown_h: int = 6) -> dict:
  
    """Anticipation et charge d'alertes (niveau patient)."""
  
    preds = np.asarray(preds, dtype=bool)
    
    n_rows, n_pat = len(preds), len(ctx.starts)
   
    big = 10 ** 9
   
    first_alert = np.minimum.reduceat(np.where(preds, ctx.t, big), ctx.starts)
    
    onset = ctx.onset[ctx.starts]                      # inf si non septique

    septic = np.isfinite(onset)
    
    rel = ctx.t - ctx.onset

    in_window = preds & np.isfinite(ctx.onset) & (rel >= DT_EARLY) & (rel <= DT_LATE)
    
    hit_window = np.add.reduceat(in_window.astype(int), ctx.starts) > 0

    # définir alerted : calculer first_alert < big
    alerted = first_alert < big
  
    detected = septic & alerted & (first_alert <= onset + DT_LATE)
    # calculer le délai de la première alerte brute même lorsqu’elle est trop précoce
    raw_lead = onset[detected] - first_alert[detected]
  
    first_window = np.minimum.reduceat(np.where(in_window, ctx.t, big), ctx.starts)
   
    lead = onset[hit_window] - first_window[hit_window]
   
    n_episodes, ep_per_patient = count_episodes(ctx, preds, cooldown_h)
   
    nonseptic = ~septic
   
    patient_days = n_rows / 24.0
   
    n_sept = int(septic.sum())
    
    return {
       
        "n_patients": int(n_pat),
       
        "n_septic_patients": n_sept,
 
        "patient_sensitivity_window": float(hit_window[septic].mean()) if n_sept else float("nan"),
     
        "patient_detected_any": float(detected[septic].mean()) if n_sept else float("nan"),
       
        "median_first_alert_raw_h": float(np.median(raw_lead)) if len(raw_lead) else float("nan"),

        "raw_first_alert_ge_48h": int((raw_lead >= 48).sum()),
        "septic_patients_no_alert": int((septic & ~alerted).sum()),
        "septic_patients_alert_only_after_window": int((septic & alerted & (first_alert > onset + DT_LATE)).sum()),
        "missed_septic_patients": int((septic & ~hit_window).sum()),
        "early_alert_hours_septic": int((preds & np.isfinite(ctx.onset) & (rel < DT_EARLY)).sum()),
        "late_alert_hours_septic": int((preds & np.isfinite(ctx.onset) & (rel > DT_LATE)).sum()),
        "alert_episodes_per_patient": float(n_episodes / n_pat),
        "median_lead_time_h": float(np.median(lead)) if len(lead) else float("nan"),
        "lead_time_h_p25_p75": [float(np.percentile(lead, 25)), float(np.percentile(lead, 75))] if len(lead) else [float("nan")] * 2,
        "alert_hours_per_patient_day": float(preds.sum() / patient_days) if patient_days else float("nan"),
        "alert_episodes_per_patient_day": float(n_episodes / patient_days) if patient_days else float("nan"),
        "nonseptic_patients_with_alert": float((ep_per_patient[nonseptic] > 0).mean()) if nonseptic.any() else float("nan"),
        "false_alert_episodes_per_100_patient_days": float(ep_per_patient[nonseptic].sum() / patient_days * 100) if patient_days else float("nan"),
        "alerts_episodes_per_true_detection": float(n_episodes / hit_window[septic].sum()) if n_sept and hit_window[septic].sum() else float("nan"),
    }


# définir lead_times : calculer les délais dans la fenêtre utile
def lead_times(ctx: UtilityContext, preds) -> np.ndarray:
    # définir alertes binaires : convertir les données en tableau numpy
    preds = np.asarray(preds, dtype=bool)
    big = 10 ** 9
    rel = ctx.t - ctx.onset
    preds = preds & (rel >= DT_EARLY) & (rel <= DT_LATE)
    first_alert = np.minimum.reduceat(np.where(preds, ctx.t, big), ctx.starts)
    onset = ctx.onset[ctx.starts]
    ok = np.isfinite(onset) & (first_alert < big) & (first_alert <= onset + DT_LATE)
    return onset[ok] - first_alert[ok]


# définir evaluate : calculer les métriques au seuil retenu
def evaluate(ctx: UtilityContext, scores, threshold: float, cooldown_h: int = 6) -> dict:
    # définir scores de risque : convertir les données en tableau numpy
    scores = np.asarray(scores, dtype=float)
    if scores.shape != ctx.labels.shape or not np.isfinite(scores).all() or not np.isfinite(threshold):
        raise ValueError("Scores finis et alignés et seuil fini requis")
    preds = scores >= threshold
    out = {"threshold": float(threshold)}
    y = ctx.labels
    out["auroc"] = float(roc_auc_score(y, scores)) if 0 < y.sum() < len(y) else float("nan")
    out["auprc"] = float(average_precision_score(y, scores)) if y.sum() > 0 else float("nan")
    out["utility_normalized"] = float(ctx.normalized_utility(preds))
    out["utility_raw"] = ctx.raw_utility(preds)
    out.update(alert_metrics(ctx, preds, cooldown_h))
    return out


# définir bootstrap_ci : ic à 95 % par bootstrap **sur les patients** (auroc, auprc, utilité normalisée)
def bootstrap_ci(ctx: UtilityContext, scores, threshold: float, n_boot: int = 200, seed: int = 0,
                 # compléter le calcul ou les paramètres précédents avec alpha: float = 0,05) -> dict
                 alpha: float = 0.05) -> dict:
    """IC à 95 % par bootstrap **sur les patients** (AUROC, AUPRC, utilité normalisée)."""
    rng = np.random.default_rng(seed)
    scores = np.asarray(scores, dtype=float)
    preds = scores >= threshold
    n_pat = len(ctx.starts)
    row_u = np.where(preds, ctx.u_pos, ctx.u_neg)
    p_u = np.add.reduceat(row_u, ctx.starts)
    p_0 = np.add.reduceat(ctx.u_neg, ctx.starts)
    p_b = np.add.reduceat(ctx.u_best, ctx.starts)
    res = {"auroc": [], "auprc": [], "utility_normalized": []}
    for _ in range(n_boot):
        pick = rng.integers(0, n_pat, n_pat)
        den = p_b[pick].sum() - p_0[pick].sum()
        res["utility_normalized"].append((p_u[pick].sum() - p_0[pick].sum()) / den if den else np.nan)
        idx = np.concatenate([np.arange(ctx.starts[i], ctx.ends[i]) for i in pick])
        yy = ctx.labels[idx]
        if 0 < yy.sum() < len(yy):
            res["auroc"].append(roc_auc_score(yy, scores[idx]))
            res["auprc"].append(average_precision_score(yy, scores[idx]))
    lo, hi = 100 * alpha / 2, 100 * (1 - alpha / 2)
    return {k: [float(np.nanpercentile(v, lo)), float(np.nanpercentile(v, hi))] if v else [float("nan")] * 2
            for k, v in res.items()}


# définir paired_utility_ci : différence a − b : mêmes patients rééchantillonnés pour les deux modèles
def paired_utility_ci(ctx, scores_a, threshold_a, scores_b, threshold_b, n_boot=200, seed=0):
    """Différence A − B : mêmes patients rééchantillonnés pour les deux modèles."""
    a = np.where(np.asarray(scores_a) >= threshold_a, ctx.u_pos, ctx.u_neg)
    b = np.where(np.asarray(scores_b) >= threshold_b, ctx.u_pos, ctx.u_neg)
    diff = np.add.reduceat(a-b, ctx.starts)
    den = np.add.reduceat(ctx.u_best-ctx.u_neg, ctx.starts)
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(diff), len(diff))
        d = den[pick].sum()
        if d > 0:
            values.append(diff[pick].sum()/d)
    return {"difference": float(diff.sum()/den.sum()),
            "ci95": np.percentile(values, [2.5, 97.5]).tolist() if values else [float('nan')]*2,
            "valid_replicates": len(values)}
