"""Explication locale d'une alerte par occlusion de groupes de variables (indépendante du modèle).

Pour chaque variable clinique (HR, Lactate, …), on remplace toutes ses caractéristiques par la
valeur médiane du jeu d'entraînement (« patient typique ») et on mesure la baisse de risque :
Δ > 0 = la variable pousse le risque vers le haut. Ce n'est pas une valeur de Shapley exacte
(interactions ignorées) mais c'est rapide, sans dépendance et lisible pour un clinicien.
"""
# importer annotations depuis __future__
from __future__ import annotations

# importer numpy
import numpy as np
# importer pandas
import pandas as pd

# importer feature_groups depuis features
from .features import feature_groups


# définir reference_values : calculer les médianes de référence
def reference_values(X_train: pd.DataFrame) -> pd.Series:
    return X_train.median(numeric_only=True)


# définir explain_rows : pour chaque ligne de `x_rows`, les `top_k` groupes de variables les plus contributifs
def explain_rows(model, X_rows: pd.DataFrame, reference: pd.Series, top_k: int = 5) -> list[list[tuple[str, float]]]:
    """Pour chaque ligne de `X_rows`, les `top_k` groupes de variables les plus contributifs."""
    groups = feature_groups(X_rows.columns)
    names = list(groups)
    out = []
    # parcourir x_rows iterrows() en affectant chaque élément à (_, row)
    for _, row in X_rows.iterrows():
        batch = [row]
        for g in names:
            r = row.copy()
            cols = groups[g]
            r[cols] = reference[cols].to_numpy()
            batch.append(r)
        scores = model.score(pd.DataFrame(batch).reset_index(drop=True))
        deltas = scores[0] - scores[1:]
        order = np.argsort(-deltas)[:top_k]
        out.append([(names[i], float(deltas[i])) for i in order])
    return out
