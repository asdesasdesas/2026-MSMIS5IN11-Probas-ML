# documenter le rôle de ce module ou de cette méthode
"""Calibration des probabilités (isotonique, ajustée sur la validation) et indicateurs associés."""
# importer annotations depuis __future__
from __future__ import annotations

# importer numpy
import numpy as np
# importer isotonicregression depuis sklearn isotonic
from sklearn.isotonic import IsotonicRegression
# importer brier_score_loss depuis sklearn metrics
from sklearn.metrics import brier_score_loss


# définir la classe isotoniccalibrator et regrouper ses méthodes
class IsotonicCalibrator:
    def __init__(self):
        # créer un calibrateur monotone borné entre zéro et un
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=0.0, y_max=1.0)

    # définir fit : ajuster le modèle ou le transformateur
    def fit(self, scores, y):
        # ajuster le modèle ou le transformateur
        self.iso.fit(np.asarray(scores, float), np.asarray(y, float))
        # renvoyer l’objet pour conserver une interface commune entre les modèles
        return self

    # définir transform : appliquer la transformation ajustée
    def transform(self, scores) -> np.ndarray:
        # transformer les scores avec la fonction isotonique apprise sur validation
        return self.iso.predict(np.asarray(scores, float))


# définir reliability_table : bins par quantiles de probabilité prédite : (p moyenne, fréquence observée, effectif)
def reliability_table(y, p, n_bins: int = 10) -> list[dict]:
    """Bins par quantiles de probabilité prédite : (p moyenne, fréquence observée, effectif)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    edges = np.unique(np.quantile(p, np.linspace(0, 1, n_bins + 1)))
    ids = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, max(len(edges) - 2, 0))
    rows = []
    for b in np.unique(ids):
        m = ids == b
        rows.append({"p_mean": float(p[m].mean()), "freq_obs": float(y[m].mean()), "n": int(m.sum())})
    return rows


# définir calibration_metrics : mesurer la qualité de calibration
def calibration_metrics(y, p, n_bins: int = 10) -> dict:
    rows = reliability_table(y, p, n_bins)
    n = sum(r["n"] for r in rows)
    # calculer l’écart absolu entre probabilités et fréquences observées pondéré par les effectifs
    ece = sum(r["n"] * abs(r["p_mean"] - r["freq_obs"]) for r in rows) / n
    return {"brier": float(brier_score_loss(np.asarray(y), np.clip(p, 0, 1))), "ece": float(ece)}
