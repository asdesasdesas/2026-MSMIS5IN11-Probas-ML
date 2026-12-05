# importer numpy
import numpy as np
# importer pandas
import pandas as pd

# importer signals depuis sepsis_ews config
from sepsis_ews.config import SIGNALS
# importer build_features, feature_groups depuis sepsis_ews features
from sepsis_ews.features import build_features, feature_groups


# tester no future leakage
def test_no_future_leakage(small_df):
    # documenter le rôle de ce module ou de cette méthode
    """Modifier les mesures *après* l'heure t ne doit pas changer les caractéristiques jusqu'à t."""
    # définir tableau des observations horaires : réinitialiser l’index
    df = small_df[small_df["patient_id"].isin(small_df["patient_id"].unique()[:6])].reset_index(drop=True)
    # définir (x1, _) : construire les caractéristiques causales
    X1, _ = build_features(df)
    # définir df2 : appeler copy avec les paramètres indiqués
    df2 = df.copy()
    # définir identifiants des patients : sélectionner 0 dans df2['patient_id'] iloc
    pid = df2["patient_id"].iloc[0]
    # définir idx : sélectionner df2['patient_id'] == pid dans df2 index
    idx = df2.index[df2["patient_id"] == pid]
    # définir t0 : calculer len(idx) // 2
    t0 = len(idx) // 2
    # définir after : sélectionner t0 + 1: dans idx
    after = idx[t0 + 1:]
    # définir df2 loc[after, signals] : initialiser avec 999,0
    df2.loc[after, SIGNALS] = 999.0
    # définir (x2, _) : construire les caractéristiques causales
    X2, _ = build_features(df2)
    # définir upto : sélectionner :t0 + 1 dans idx
    upto = idx[: t0 + 1]
    # appeler assert_frame_equal avec les paramètres indiqués
    pd.testing.assert_frame_equal(X1.loc[upto], X2.loc[upto])
    # et les autres patients sont indépendants
    # définir other : sélectionner df['patient_id'] != pid dans df index
    other = df.index[df["patient_id"] != pid]
    # appeler assert_frame_equal avec les paramètres indiqués
    pd.testing.assert_frame_equal(X1.loc[other], X2.loc[other])


# tester forward fill and time since last
def test_forward_fill_and_time_since_last():
    # définir tableau des observations horaires : appeler dataframe avec les paramètres indiqués
    df = pd.DataFrame({c: [np.nan] * 5 for c in SIGNALS})
    # définir df['hr'] : regrouper les éléments indiqués
    df["HR"] = [80, np.nan, np.nan, 90, np.nan]
    # parcourir ('age', 'gender', 'unit1', 'unit2', 'hospadmtime') en affectant chaque élément à c
    for c in ("Age", "Gender", "Unit1", "Unit2", "HospAdmTime"):
        # définir df[c] : initialiser avec 0,0
        df[c] = 0.0
    # définir df['iculos'] : créer une suite d’indices
    df["ICULOS"] = np.arange(1, 6, dtype=float)
    # définir df['sepsislabel'] : initialiser avec 0
    df["SepsisLabel"] = 0
    # appeler insert avec les paramètres indiqués puis appeler insert avec les paramètres indiqués
    df.insert(0, "patient_id", "x"); df.insert(1, "hospital", "A")
    # définir (x, fam) : construire les caractéristiques causales
    X, fam = build_features(df)
    # vérifier que x['hr'] tolist()[:3] == [80, 80, 80] and x['hr'] iloc[4] == 90
    assert X["HR"].tolist()[:3] == [80, 80, 80] and X["HR"].iloc[4] == 90
    # vérifier que x['hr_tsl'] tolist() == [0, 1, 2, 0, 1]
    assert X["HR_tsl"].tolist() == [0, 1, 2, 0, 1]
    # vérifier que x['hr_n'] tolist() == [1, 1, 1, 2, 2]
    assert X["HR_n"].tolist() == [1, 1, 1, 2, 2]
    # vérifier que np isnan(x['lactate']) all()
    assert np.isnan(X["Lactate"]).all()            # jamais mesuré -> reste nan (pas d'invention)


# tester families cover all columns
def test_families_cover_all_columns(small_df):
    # définir tableau des observations horaires : réinitialiser l’index
    df = small_df.iloc[:300].reset_index(drop=True)
    # définir (x, fam) : construire les caractéristiques causales
    X, fam = build_features(df)
    # vérifier que set(x columns) == {c for v in fam values() for c in v}
    assert set(X.columns) == {c for v in fam.values() for c in v}
    # définir groups : appeler feature_groups avec les paramètres indiqués
    groups = feature_groups(X.columns)
    # vérifier que 'hr' in groups and 'bilirubin_direct' in groups and ('scores_cliniques' in groups)
    assert "HR" in groups and "Bilirubin_direct" in groups and "scores_cliniques" in groups
