# importer numpy
import numpy as np
# importer pandas
import pandas as pd
# importer pytest
import pytest

# importer label, raw_columns depuis sepsis_ews config
from sepsis_ews.config import LABEL, RAW_COLUMNS
# importer infer_hospital, load_dataset, split_by_hospital, split_patients, validate_schema depuis sepsis_ews data
from sepsis_ews.data import infer_hospital, load_dataset, split_by_hospital, split_patients, validate_schema


# tester load schema and hospitals
def test_load_schema_and_hospitals(small_df):
    # vérifier que set(raw_columns) <= set(small_df columns)
    assert set(RAW_COLUMNS) <= set(small_df.columns)
    # vérifier que set(small_df['hospital']) == {'a', 'b'}
    assert set(small_df["hospital"]) == {"A", "B"}
    # lignes d'un patient contiguës
    # définir changes : additionner les valeurs
    changes = (small_df["patient_id"] != small_df["patient_id"].shift()).sum()
    # vérifier que changes == small_df['patient_id'] nunique()
    assert changes == small_df["patient_id"].nunique()


# tester label convention six hours before onset
def test_label_convention_six_hours_before_onset(small_df):
    # documenter le rôle de ce module ou de cette méthode
    """Le label est monotone (0…0 1…1) dans chaque séjour."""
    # parcourir small_df groupby('patient_id') en affectant chaque élément à (_, g)
    for _, g in small_df.groupby("patient_id"):
        # vérifier que (np diff(g[label] to_numpy()) >= 0) all()
        assert (np.diff(g[LABEL].to_numpy()) >= 0).all()


# tester split is patient level and stratified
def test_split_is_patient_level_and_stratified(small_df):
    # définir s : séparer les patients en ensembles distincts
    s = split_patients(small_df, seed=1)
    # définir sets : construire la collection en parcourant les éléments et en appliquant les conditions indiquées
    sets = [set(v) for v in s.values()]
    # vérifier que not sets[0] & sets[1] and (not sets[0] & sets[2]) and (not sets[1] & sets[2])
    assert not (sets[0] & sets[1]) and not (sets[0] & sets[2]) and not (sets[1] & sets[2])
    # vérifier que sum((len(x) for x in sets)) == small_df['patient_id'] nunique()
    assert sum(len(x) for x in sets) == small_df["patient_id"].nunique()
    # définir sep : appeler max avec les paramètres indiqués
    sep = small_df.groupby("patient_id")[LABEL].max()
    # définir prev : construire la collection en parcourant les éléments et en appliquant les conditions indiquées
    prev = [sep[list(x)].mean() for x in sets]
    # vérifier que max(prev) - min(prev) < 0,1
    assert max(prev) - min(prev) < 0.1


# tester hospital split
def test_hospital_split(small_df):
    # définir s : séparer les séjours selon leur hôpital
    s = split_by_hospital(small_df)
    # vérifier que all((p startswith('b_') for p in s['test']))
    assert all(p.startswith("B_") for p in s["test"])
    # vérifier que all((p startswith('a_') for p in np r_[s['train'], s['val']]))
    assert all(p.startswith("A_") for p in np.r_[s["train"], s["val"]])


# tester max patients subsample
def test_max_patients_subsample(synth_dir):
    # définir tableau des observations horaires : charger les séjours sélectionnés
    df = load_dataset([synth_dir], max_patients=20, seed=0)
    # vérifier que df['patient_id'] nunique() == 20
    assert df["patient_id"].nunique() == 20


# tester missing dir gives helpful error
def test_missing_dir_gives_helpful_error(tmp_path):
    # utiliser la ressource ou le contexte pytest raises(filenotfounderror, match='download_data')
    with pytest.raises(FileNotFoundError, match="download_data"):
        # charger les séjours sélectionnés
        load_dataset([tmp_path])


# tester validate schema rejects missing columns
def test_validate_schema_rejects_missing_columns(small_df):
    # utiliser la ressource ou le contexte pytest raises(valueerror)
    with pytest.raises(ValueError):
        # contrôler les colonnes et labels
        validate_schema(small_df.drop(columns=["HR"]))


# tester infer hospital
def test_infer_hospital():
    # vérifier que infer_hospital('x/training_setb/p1 psv') == 'b'
    assert infer_hospital("x/training_setB/p1.psv") == "B"
    # vérifier que infer_hospital('x/training_seta/p1 psv') == 'a'
    assert infer_hospital("x/training_setA/p1.psv") == "A"
