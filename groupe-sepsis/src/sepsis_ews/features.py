"""Imputation causale + caractéristiques glissantes.

Toutes les caractéristiques à l'heure *t* n'utilisent que des mesures d'heures ≤ *t*
(pas de fuite du futur) — c'est vérifié par `tests/test_features.py`.

Familles (utiles pour l'ablation) :
  - ``last``     : dernière valeur connue (imputation par report en avant, « forward fill »)
  - ``missing``  : irrégularité de l'échantillonnage (heures depuis la dernière mesure, nb de mesures)
  - ``rolling``  : moyenne/écart-type/min/max glissants sur 6 h et variation sur 6 h (signes vitaux)
  - ``scores``   : scores cliniques simples (SIRS, indice de choc, MAP < 65, …)
  - ``static``   : âge, sexe, unité, délai d'admission, heures de séjour
"""
# importer annotations depuis __future__
from __future__ import annotations

# importer numpy
import numpy as np
# importer pandas
import pandas as pd

# importer demographics, signals, time_col, vitals depuis config
from .config import DEMOGRAPHICS, SIGNALS, TIME_COL, VITALS
# importer validate_timeline depuis data
from .data import validate_timeline

# définir window : initialiser avec 6
WINDOW = 6


# définir _prefix_group : nom de la variable clinique d'une caractéristique (pour regrouper les explications)
def _prefix_group(name: str) -> str:
    # documenter le rôle de ce module ou de cette méthode
    """Nom de la variable clinique d'une caractéristique (pour regrouper les explications)."""
    # parcourir sorted(signals, key=len, reverse=true) en affectant chaque élément à s
    for s in sorted(SIGNALS, key=len, reverse=True):
        # vérifier la condition name == s or name startswith(s + '_') avant d’exécuter ce bloc
        if name == s or name.startswith(s + "_"):
            # renvoyer le résultat : calculer s
            return s
    # vérifier la condition name in ('sirs_count', 'shock_index', 'map_lt65', 'qsofa_like') avant d’exécuter ce bloc
    if name in ("sirs_count", "shock_index", "map_lt65", "qsofa_like"):
        # renvoyer le résultat : initialiser avec 'scores_cliniques'
        return "scores_cliniques"
    # vérifier la condition name in ('iculos', 'hospadmtime') avant d’exécuter ce bloc
    if name in ("ICULOS", "HospAdmTime"):
        # renvoyer le résultat : initialiser avec 'temps_sejour'
        return "temps_sejour"
    # vérifier la condition name in ('age', 'gender', 'unit1', 'unit2') avant d’exécuter ce bloc
    if name in ("Age", "Gender", "Unit1", "Unit2"):
        # renvoyer le résultat : initialiser avec 'demographie'
        return "demographie"
    # renvoyer le résultat : calculer name
    return name


# définir build_features : retourne (x, familles) alignés sur l'index de `df` (qui doit avoir un index 0 n-1)
def build_features(df: pd.DataFrame, window: int = WINDOW) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    # documenter le rôle de ce module ou de cette méthode
    """Retourne (X, familles) alignés sur l'index de `df` (qui doit avoir un index 0..n-1)."""
    # vérifier la condition not df index equals(pd rangeindex(len(df))) avant d’exécuter ce bloc
    if not df.index.equals(pd.RangeIndex(len(df))):
        # signaler une erreur : valueerror('df doit avoir un rangeindex (utiliser reset_index(drop=true)) ')
        raise ValueError("df doit avoir un RangeIndex (utiliser reset_index(drop=True)).")
    # vérifier la condition window < 1 avant d’exécuter ce bloc
    if window < 1:
        # signaler une erreur : valueerror('fenêtre positive requise')
        raise ValueError("Fenêtre positive requise")
    # contrôler la chronologie des séjours
    validate_timeline(df, check_labels=False)
    # définir tableau des observations horaires : appeler copy avec les paramètres indiqués
    df = df.copy()
    # bornes physiques minimales, pas des seuils diagnostiques : conserver les valeurs extrêmes plausibles
    # définir df[signals + demographics] : remplacer les valeurs indiquées
    df[SIGNALS + DEMOGRAPHICS] = df[SIGNALS + DEMOGRAPHICS].replace([np.inf, -np.inf], np.nan)
    # parcourir ['hr', 'resp', 'sbp', 'dbp', 'map', 'wbc', 'lactate'] en affectant chaque élément à c
    for c in ["HR", "Resp", "SBP", "DBP", "MAP", "WBC", "Lactate"]:
        # définir df[c] : conserver les valeurs satisfaisant la condition
        df[c] = df[c].where(df[c] >= 0)
    # définir df['o2sat'] : conserver les valeurs satisfaisant la condition
    df["O2Sat"] = df["O2Sat"].where(df["O2Sat"].between(0, 100))
    # définir identifiants des patients : sélectionner 'patient_id' dans df
    pid = df["patient_id"]
    # définir groupes par patient : regrouper les observations selon la clé
    g = df.groupby("patient_id", sort=False)
    # définir indicateurs de présence des mesures : repérer les valeurs présentes
    meas = df[SIGNALS].notna()

    # 1 imputation causale par report de la dernière valeur
    # propager chaque dernière mesure uniquement vers les heures suivantes du même patient
    ff = g[SIGNALS].ffill()
    # définir caractéristiques du modèle : regrouper les éléments indiqués
    X: dict[str, pd.Series | np.ndarray] = {}
    # définir familles de caractéristiques : regrouper les éléments indiqués
    families: dict[str, list[str]] = {}

    # définir families['last'] : appeler list avec les paramètres indiqués
    families["last"] = list(SIGNALS)
    # parcourir signals en affectant chaque élément à c
    for c in SIGNALS:
        # définir x[c] : convertir en tableau numpy
        X[c] = ff[c].to_numpy()

    # 2 irrégularité : temps depuis la dernière mesure, nombre de mesures cumulé
    # numéroter les heures séparément pour chaque patient en commençant à zéro
    pos = g.cumcount().to_numpy()
    # enregistrer la position horaire de chaque mesure réelle et laisser les autres positions manquantes
    last_pos = pd.DataFrame(np.where(meas.to_numpy(), pos[:, None], np.nan), columns=SIGNALS, index=df.index)
    # propager la position de la dernière mesure réelle dans le même séjour
    last_pos = last_pos.groupby(pid, sort=False).ffill()
    # soustraire la position de la dernière mesure à l’heure actuelle pour mesurer son ancienneté
    tsl = pos[:, None] - last_pos.to_numpy()
    # compter les mesures réellement effectuées depuis le début de chaque séjour
    cnt = meas.astype(int).groupby(pid, sort=False).cumsum().to_numpy()
    # définir fam : regrouper les éléments indiqués
    fam = []
    # parcourir enumerate(signals) en affectant chaque élément à (j, c)
    for j, c in enumerate(SIGNALS):
        # ajouter l’ancienneté de la dernière mesure pour cette variable
        X[f"{c}_tsl"] = tsl[:, j]
        # ajouter le nombre cumulé de mesures réelles de cette variable
        X[f"{c}_n"] = cnt[:, j]
        # mettre à jour fam : regrouper les éléments indiqués
        fam += [f"{c}_tsl", f"{c}_n"]
    # définir families['missing'] : calculer fam
    families["missing"] = fam

    # 3 statistiques glissantes sur les signes vitaux (déjà imputés)
    # définir fam : regrouper les éléments indiqués
    fam = []
    # définir ffv : sélectionner vitals dans ff
    ffv = ff[VITALS]
    # construire pour chaque patient une fenêtre rétrospective sur les signes vitaux
    roll = ffv.groupby(pid, sort=False).rolling(window, min_periods=1)
    # parcourir ('mean', 'min', 'max') en affectant chaque élément à stat
    for stat in ("mean", "min", "max"):
        # calculer la statistique glissante puis rétablir l’ordre des lignes initiales
        r = getattr(roll, stat)().reset_index(level=0, drop=True).reindex(df.index)
        # parcourir vitals en affectant chaque élément à c
        for c in VITALS:
            # définir x[f'{c}_{stat}{window}'] : convertir en tableau numpy
            X[f"{c}_{stat}{window}"] = r[c].to_numpy()
            # ajouter un élément à la liste
            fam.append(f"{c}_{stat}{window}")
    # définir r : réaligner sur l’index demandé
    r = roll.std().reset_index(level=0, drop=True).reindex(df.index)
    # calculer la variation entre l’heure actuelle et celle située une fenêtre auparavant
    diff = ffv.groupby(pid, sort=False).diff(window)
    # parcourir vitals en affectant chaque élément à c
    for c in VITALS:
        # définir x[f'{c}_std{window}'] : convertir en tableau numpy
        X[f"{c}_std{window}"] = r[c].to_numpy()
        # définir x[f'{c}_delta{window}'] : convertir en tableau numpy
        X[f"{c}_delta{window}"] = diff[c].to_numpy()
        # mettre à jour fam : regrouper les éléments indiqués
        fam += [f"{c}_std{window}", f"{c}_delta{window}"]
    # définir families['rolling'] : calculer fam
    families["rolling"] = fam

    # 4 scores cliniques simples calculés sur les dernières valeurs connues
    # définir f : calculer ff
    f = ff
    # définir (temp, hr, resp, wbc, paco2) : regrouper les éléments indiqués
    temp, hr, resp, wbc, paco2 = f["Temp"], f["HR"], f["Resp"], f["WBC"], f["PaCO2"]
    # définir (sbp, mapv) : regrouper les éléments indiqués
    sbp, mapv = f["SBP"], f["MAP"]
    # définir nombre de critères sirs : calculer ((temp > 38) | (temp < 36)) astype(float) + (hr > 90) astype(float) + ((resp > 20) | (paco2 < 32)) astype(float) + ((wbc > 12) | (wbc < 4)) astype(float)
    sirs = (
        # compléter le calcul ou les paramètres précédents avec ((temp > 38) | (temp < 36)) astype(float)
        ((temp > 38) | (temp < 36)).astype(float)
        # compléter le calcul ou les paramètres précédents avec + (hr > 90) astype(float)
        + (hr > 90).astype(float)
        # compléter le calcul ou les paramètres précédents avec + ((resp > 20) | (paco2 < 32)) astype(float)
        + ((resp > 20) | (paco2 < 32)).astype(float)
        # compléter le calcul ou les paramètres précédents avec + ((wbc > 12) | (wbc < 4)) astype(float)
        + ((wbc > 12) | (wbc < 4)).astype(float)
    # terminer la construction ou l’appel commencé plus haut
    )
    # définir x['sirs_count'] : convertir en tableau numpy
    X["sirs_count"] = sirs.to_numpy()
    # calculer le rapport fréquence cardiaque sur pression systolique et neutraliser les divisions infinies
    X["shock_index"] = (hr / sbp).replace([np.inf, -np.inf], np.nan).to_numpy()
    # indiquer une pression artérielle moyenne sous soixante-cinq en conservant les valeurs inconnues
    X["map_lt65"] = (mapv < 65).astype(float).where(mapv.notna()).to_numpy()
    # additionner deux critères disponibles du qsofa sans prétendre calculer le score clinique complet
    X["qsofa_like"] = ((resp >= 22).astype(float) + (sbp <= 100).astype(float)).to_numpy()
    # définir families['scores'] : regrouper les éléments indiqués
    families["scores"] = ["sirs_count", "shock_index", "map_lt65", "qsofa_like"]

    # 5 variables statiques / temps
    # parcourir demographics + [time_col] en affectant chaque élément à c
    for c in DEMOGRAPHICS + [TIME_COL]:
        # définir x[c] : convertir en tableau numpy
        X[c] = df[c].to_numpy()
    # définir families['static'] : calculer demographics + [time_col]
    families["static"] = DEMOGRAPHICS + [TIME_COL]

    # assembler les caractéristiques en flottants de trente-deux bits pour limiter la mémoire
    out = pd.DataFrame(X, index=df.index).astype("float32")
    # renvoyer le résultat : regrouper les éléments indiqués
    return out, families


# définir feature_groups : regroupe les noms de caractéristiques par variable clinique (pour l'explication locale)
def feature_groups(columns) -> dict[str, list[str]]:
    # documenter le rôle de ce module ou de cette méthode
    """Regroupe les noms de caractéristiques par variable clinique (pour l'explication locale)."""
    # définir groups : regrouper les éléments indiqués
    groups: dict[str, list[str]] = {}
    # parcourir columns en affectant chaque élément à c
    for c in columns:
        # ajouter un élément à la liste
        groups.setdefault(_prefix_group(c), []).append(c)
    # renvoyer le résultat : calculer groups
    return groups


# définir baseline_columns : jeu réduit pour la baseline logistique : dernières valeurs + statiques
def baseline_columns() -> list[str]:
    # documenter le rôle de ce module ou de cette méthode
    """Jeu réduit pour la baseline logistique : dernières valeurs + statiques."""
    # renvoyer le résultat : calculer list(signals) + demographics + [time_col]
    return list(SIGNALS) + DEMOGRAPHICS + [TIME_COL]
