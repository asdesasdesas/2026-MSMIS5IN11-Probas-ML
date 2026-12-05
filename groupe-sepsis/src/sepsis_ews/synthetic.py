"""Générateur de séjours synthétiques au format PhysioNet 2019 (tests, démo, plan B hors-ligne).

⚠️ Données **fictives** : elles servent à vérifier le code de bout en bout, pas à produire
des résultats scientifiques. Les chiffres du rapport doivent venir des données réelles.
"""
# importer annotations depuis __future__
from __future__ import annotations

# importer path depuis pathlib
from pathlib import Path

# importer numpy
import numpy as np
# importer pandas
import pandas as pd

# importer demographics, label, labs, raw_columns, signals, time_col, vitals depuis config
from .config import DEMOGRAPHICS, LABEL, LABS, RAW_COLUMNS, SIGNALS, TIME_COL, VITALS

# (valeur de base, effet du sepsis à sévérité maximale, bruit)
# définir _vital_params : regrouper les éléments indiqués
_VITAL_PARAMS = {
    # renseigner l’entrée "hr" du dictionnaire avec le calcul indiqué
    "HR": (82, 28, 7), "O2Sat": (97, -4, 1.5), "Temp": (36.9, 1.4, 0.35),
    # renseigner l’entrée "sbp" du dictionnaire avec le calcul indiqué
    "SBP": (122, -32, 9), "MAP": (84, -22, 7), "DBP": (64, -14, 6),
    # renseigner l’entrée "resp" du dictionnaire avec le calcul indiqué
    "Resp": (17, 9, 2.5), "EtCO2": (36, -5, 3),
# terminer la construction ou l’appel commencé plus haut
}
# définir _lab_params : regrouper les éléments indiqués
_LAB_PARAMS = {
    # renseigner l’entrée "lactate" du dictionnaire avec le calcul indiqué
    "Lactate": (1.1, 3.2, 0.4), "WBC": (8.5, 8.0, 2.0), "Creatinine": (0.95, 1.3, 0.2),
    # renseigner l’entrée "platelets" du dictionnaire avec le calcul indiqué
    "Platelets": (230, -110, 40), "BUN": (17, 22, 5), "Bilirubin_total": (0.8, 2.2, 0.3),
    # renseigner l’entrée "ph" du dictionnaire avec le calcul indiqué
    "pH": (7.40, -0.12, 0.03), "PaCO2": (40, -8, 4), "HCO3": (24, -6, 2), "Glucose": (115, 40, 20),
# terminer la construction ou l’appel commencé plus haut
}


# définir _gen_patient : recevoir les paramètres rng, septic
def _gen_patient(rng: np.random.Generator, septic: bool) -> pd.DataFrame:
    # définir n : appeler int avec les paramètres indiqués
    n = int(rng.integers(20, 110))
    # définir t : créer une suite d’indices
    t = np.arange(n)
    # définir sev : initialiser un tableau de zéros
    sev = np.zeros(n)
    # définir heures de début clinique : initialiser avec none
    onset = None
    # vérifier la condition septic avant d’exécuter ce bloc
    if septic:
        # définir heures de début clinique : appeler int avec les paramètres indiqués
        onset = int(rng.integers(10, n - 3))                   # t_sepsis clinique
        # définir ramp : tirer des entiers aléatoires
        ramp = rng.integers(10, 22)                            # durée de dégradation avant l'apparition
        # définir sev : borner les valeurs
        sev = np.clip((t - (onset - ramp)) / ramp, 0, 1.3)
    # « faux amis » : épisodes transitoires d'allure septique chez des patients non septiques
    # vérifier la condition not septic and rng random() < 0,25 avant d’exécuter ce bloc
    if not septic and rng.random() < 0.25:
        # définir c : appeler int avec les paramètres indiqués
        c = int(rng.integers(3, max(4, n - 3)))
        # définir sev : borner les valeurs
        sev = np.clip(0.8 * np.exp(-0.5 * ((t - c) / 3.0) ** 2), 0, 1)
    # définir frailty : appeler normal avec les paramètres indiqués
    frailty = rng.normal(0, 0.15)                              # hétérogénéité inter-patients
    # définir data : construire la collection en parcourant les éléments et en appliquant les conditions indiquées
    data: dict[str, np.ndarray] = {c: np.full(n, np.nan) for c in RAW_COLUMNS}

    # parcourir vitals en affectant chaque élément à v
    for v in VITALS:
        # définir (base, eff, sd) : sélectionner v dans _vital_params
        base, eff, sd = _VITAL_PARAMS[v]
        # définir sig : calculer base * (1 + 0,04 * frailty) + 0,6 * eff * (sev + 0,4 * frailty) + rng normal(0, sd, n)
        sig = base * (1 + 0.04 * frailty) + 0.6 * eff * (sev + 0.4 * frailty) + rng.normal(0, sd, n)
        # définir p_meas : choisir la valeur selon la condition v != 'etco2'
        p_meas = 0.92 if v != "EtCO2" else 0.05
        # définir sig[rng random(n) > p_meas] : calculer np nan
        sig[rng.random(n) > p_meas] = np.nan
        # définir data[v] : calculer sig
        data[v] = sig
    # parcourir labs en affectant chaque élément à lab
    for lab in LABS:
        # vérifier la condition lab in _lab_params avant d’exécuter ce bloc
        if lab in _LAB_PARAMS:
            # définir (base, eff, sd) : sélectionner lab dans _lab_params
            base, eff, sd = _LAB_PARAMS[lab]
            # définir sig : calculer base + 0,6 * eff * (sev + 0,3 * frailty) + rng normal(0, sd, n)
            sig = base + 0.6 * eff * (sev + 0.3 * frailty) + rng.normal(0, sd, n)
            # bilans prélevés toutes les ~12 h, parfois plus souvent si le patient va mal
            # définir p : calculer 0,07 + 0,08 * np clip(sev, 0, 1)
            p = 0.07 + 0.08 * np.clip(sev, 0, 1)
            # définir sig[rng random(n) > p] : calculer np nan
            sig[rng.random(n) > p] = np.nan
            # définir data[lab] : calculer sig
            data[lab] = sig
        # traiter le cas contraire à la condition précédente
        else:
            # définir sig : appeler normal avec les paramètres indiqués
            sig = rng.normal(0, 1, n)
            # définir sig[rng random(n) > 0,03] : calculer np nan
            sig[rng.random(n) > 0.03] = np.nan                 # variables presque jamais mesurées
            # définir data[lab] : calculer sig
            data[lab] = sig

    # définir data['age'] : appeler full avec les paramètres indiqués
    data["Age"] = np.full(n, float(rng.integers(20, 90)))
    # définir data['gender'] : appeler full avec les paramètres indiqués
    data["Gender"] = np.full(n, float(rng.integers(0, 2)))
    # définir unit : appeler float avec les paramètres indiqués
    unit = float(rng.integers(0, 2))
    # définir (data['unit1'], data['unit2']) : regrouper les éléments indiqués
    data["Unit1"], data["Unit2"] = np.full(n, unit), np.full(n, 1 - unit)
    # définir data['hospadmtime'] : appeler full avec les paramètres indiqués
    data["HospAdmTime"] = np.full(n, -float(rng.exponential(30)))
    # définir data[time_col] : convertir vers le type demandé
    data[TIME_COL] = (t + 1).astype(float)
    # définir lab_arr : initialiser un tableau de zéros
    lab_arr = np.zeros(n)
    # vérifier la condition septic avant d’exécuter ce bloc
    if septic:
        # définir lab_arr[max(onset - 6, 0):] : initialiser avec 1
        lab_arr[max(onset - 6, 0):] = 1                        # convention du challenge : label = t_sepsis - 6 h
    # définir data[label] : calculer lab_arr
    data[LABEL] = lab_arr
    # renvoyer le résultat : sélectionner raw_columns dans pd dataframe(data)
    return pd.DataFrame(data)[RAW_COLUMNS]


# définir generate_dataset : recevoir les paramètres n_patients, prevalence, seed, hospital_shift
def generate_dataset(n_patients: int = 600, prevalence: float = 0.15, seed: int = 0,
                     # compléter le calcul ou les paramètres précédents avec hospital_shift: float = 0,0) -> list[tuple[str, pd dataframe]]
                     hospital_shift: float = 0.0) -> list[tuple[str, pd.DataFrame]]:
    # définir générateur aléatoire : initialiser le générateur pseudo-aléatoire
    rng = np.random.default_rng(seed)
    # définir out : regrouper les éléments indiqués
    out = []
    # parcourir range(n_patients) en affectant chaque élément à i
    for i in range(n_patients):
        # définir tableau des observations horaires : appeler _gen_patient avec les paramètres indiqués
        df = _gen_patient(rng, septic=bool(rng.random() < prevalence))
        # vérifier la condition hospital_shift avant d’exécuter ce bloc
        if hospital_shift:
            # définir df['hr'] : calculer df['hr'] + hospital_shift
            df["HR"] = df["HR"] + hospital_shift
        # ajouter un élément à la liste
        out.append((f"p{i + 1:06d}", df))
    # renvoyer le résultat : calculer out
    return out


# définir write_synthetic : écrit `training_seta/` et `training_setb/` (le second avec un léger décalage de distribution)
def write_synthetic(out_dir: str | Path, n_patients: int = 600, seed: int = 0, prevalence: float = 0.15) -> Path:
    # documenter le rôle de ce module ou de cette méthode
    """Écrit `training_setA/` et `training_setB/` (le second avec un léger décalage de distribution)."""
    # définir out_dir : appeler path avec les paramètres indiqués
    out_dir = Path(out_dir)
    # créer le répertoire si nécessaire
    out_dir.mkdir(parents=True, exist_ok=True)
    # vérifier la condition any(out_dir rglob('* psv')) avant d’exécuter ce bloc
    if any(out_dir.rglob("*.psv")):
        # signaler une erreur : valueerror('utiliser un dossier synthétique vide pour éviter de mélanger les générations')
        raise ValueError("Utiliser un dossier synthétique vide pour éviter de mélanger les générations")
    # appeler touch avec les paramètres indiqués
    (out_dir / ".synthetic").touch()
    # définir na : calculer n_patients // 2
    nA = n_patients // 2
    # parcourir (('training_seta', na, 0,0, seed, 0), ('training_setb', n_patients - na, 4 0, seed + 1, 100000)) en affectant chaque élément à (name, n, shift, sd, offset)
    for name, n, shift, sd, offset in (("training_setA", nA, 0.0, seed, 0),
                                       # compléter le calcul ou les paramètres précédents avec ("training_setb", n_patients - na, 4,0, seed + 1, 100000))
                                       ("training_setB", n_patients - nA, 4.0, seed + 1, 100000)):
        # définir d : calculer out_dir / name
        d = out_dir / name
        # créer le répertoire si nécessaire
        d.mkdir(parents=True, exist_ok=True)
        # parcourir generate_dataset(n, prevalence, sd, shift) en affectant chaque élément à (pid, df)
        for pid, df in generate_dataset(n, prevalence, sd, shift):
            # définir num : calculer int(pid[1:]) + offset
            num = int(pid[1:]) + offset
            # exporter le tableau csv
            df.to_csv(d / f"p{num:06d}.psv", sep="|", index=False, na_rep="NaN")
    # renvoyer le résultat : calculer out_dir
    return out_dir
