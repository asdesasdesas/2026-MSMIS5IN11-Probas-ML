# documenter le rôle de ce module ou de cette méthode
"""Constantes du jeu de données PhysioNet/CinC Challenge 2019 et paramètres par défaut."""
# importer annotations depuis __future__
from __future__ import annotations

# importer os
import os
# importer dataclass, field depuis dataclasses
from dataclasses import dataclass, field
# importer path depuis pathlib
from pathlib import Path

# énumérer les huit signes vitaux disponibles chaque heure
VITALS = ["HR", "O2Sat", "Temp", "SBP", "MAP", "DBP", "Resp", "EtCO2"]
# énumérer les vingt-six variables biologiques du challenge
LABS = [
    # compléter le calcul ou les paramètres précédents avec "baseexcess", "hco3", "fio2", "ph", "paco2", "sao2", "ast", "bun",
    "BaseExcess", "HCO3", "FiO2", "pH", "PaCO2", "SaO2", "AST", "BUN",
    # compléter le calcul ou les paramètres précédents avec "alkalinephos", "calcium", "chloride", "creatinine", "bilirubin_direct",
    "Alkalinephos", "Calcium", "Chloride", "Creatinine", "Bilirubin_direct",
    # compléter le calcul ou les paramètres précédents avec "glucose", "lactate", "magnesium", "phosphate", "potassium",
    "Glucose", "Lactate", "Magnesium", "Phosphate", "Potassium",
    # compléter le calcul ou les paramètres précédents avec "bilirubin_total", "troponini", "hct", "hgb", "ptt", "wbc", "fibrinogen",
    "Bilirubin_total", "TroponinI", "Hct", "Hgb", "PTT", "WBC", "Fibrinogen",
    # compléter le calcul ou les paramètres précédents avec "platelets",
    "Platelets",
# terminer la construction ou l’appel commencé plus haut
]
# rassembler les trente-quatre variables susceptibles de manquer
SIGNALS = VITALS + LABS                      # 34 variables mesurées de façon irrégulière
# définir les cinq variables générales hors temps de séjour
DEMOGRAPHICS = ["Age", "Gender", "Unit1", "Unit2", "HospAdmTime"]
# identifier la colonne donnant les heures de réanimation
TIME_COL = "ICULOS"                          # heures depuis l'admission en réanimation
# identifier la cible binaire à prédire
LABEL = "SepsisLabel"
# rassembler les quarante variables et la cible pour valider les fichiers
RAW_COLUMNS = SIGNALS + DEMOGRAPHICS + [TIME_COL, LABEL]   # 41 colonnes

# paramètres de la métrique d'utilité officielle (reyna et al , 2020)
# fixer le début de la fenêtre utile à douze heures avant le sepsis
DT_EARLY = -12.0
# fixer le moment idéal à six heures avant le sepsis
DT_OPTIMAL = -6.0
# fixer la fin de la fenêtre utile à trois heures après le sepsis
DT_LATE = 3.0
# attribuer une récompense maximale de un à une alerte au moment idéal
MAX_U_TP = 1.0
# fixer la pénalité maximale à moins deux pour une absence d’alerte
MIN_U_FN = -2.0
# pénaliser une fausse alerte de cinq centièmes
U_FP = -0.05
# ne donner ni récompense ni pénalité pour une absence d’alerte justifiée
U_TN = 0.0


# appliquer le décorateur dataclass
@dataclass
# définir la classe runconfig et regrouper ses méthodes
class RunConfig:
    # documenter le rôle de ce module ou de cette méthode
    """Configuration d'une exécution complète (voir `sepsis-ews run --help`)."""

    # définir data_dirs : appeler field avec les paramètres indiqués
    data_dirs: list = field(default_factory=list)
    # définir out_dir : initialiser avec 'results'
    out_dir: str = "results"
    # définir graine aléatoire : initialiser avec 42
    seed: int = 42
    # définir max_patients : initialiser avec none
    max_patients: int | None = None
    # fixer le nombre de rééchantillonnages pour les intervalles de confiance
    n_boot: int = 200
    # définir cooldown_h : initialiser avec 6
    cooldown_h: int = 6                      # fenêtre de regroupement des alertes en « épisodes »
    # définir split_mode : initialiser avec 'patient'
    split_mode: str = "patient"              # "patient" (aléatoire stratifié) | "hospital" (a -> b)
    # définir gbm : initialiser avec 'hgb'
    gbm: str = "hgb"                         # "hgb" (scikit-learn) | "lgbm" (lightgbm, optionnel)
    # donner davantage de poids aux observations positives rares
    pos_weight: float = 5.0
    # limiter le nombre d’itérations de boosting
    max_iter: int = 300
    # définir ablation : initialiser avec false
    ablation: bool = False
    # définir cache : initialiser avec true
    cache: bool = True
    # utiliser six heures de données pour les caractéristiques glissantes
    window: int = 6
    # définir source : initialiser avec 'unknown'
    source: str = "unknown"  # unknown / synthetic / physionet


# définir env : lit une variable d'environnement (cf ` env example`)
def env(name: str, default: str | None = None) -> str | None:
    # documenter le rôle de ce module ou de cette méthode
    """Lit une variable d'environnement (cf. `.env.example`)."""
    # renvoyer le résultat : appeler get avec les paramètres indiqués
    return os.environ.get(name, default)


# définir default_data_dirs : recevoir les paramètres
def default_data_dirs() -> list[str]:
    # définir root : appeler env avec les paramètres indiqués
    root = env("SEPSIS_DATA_DIR", "data/raw")
    # renvoyer le résultat : regrouper les éléments indiqués
    return [str(root)]


# définir results_dir : recevoir les paramètres
def results_dir() -> Path:
    # renvoyer le résultat : appeler path avec les paramètres indiqués
    return Path(env("SEPSIS_RESULTS_DIR", "results"))
