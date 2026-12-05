# importer sys
import sys
# importer path depuis pathlib
from pathlib import Path

# importer pytest
import pytest

# appeler insert avec les paramètres indiqués
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))


# appliquer le décorateur pytest fixture(scope='session')
@pytest.fixture(scope="session")
# définir synth_dir : recevoir les paramètres tmp_path_factory
def synth_dir(tmp_path_factory):
    # importer write_synthetic depuis sepsis_ews synthetic
    from sepsis_ews.synthetic import write_synthetic
    # définir d : appeler mktemp avec les paramètres indiqués
    d = tmp_path_factory.mktemp("synth")
    # appeler write_synthetic avec les paramètres indiqués
    write_synthetic(d, n_patients=160, seed=3)
    # renvoyer le résultat : calculer d
    return d


# appliquer le décorateur pytest fixture(scope='session')
@pytest.fixture(scope="session")
# définir small_df : recevoir les paramètres synth_dir
def small_df(synth_dir):
    # importer load_dataset depuis sepsis_ews data
    from sepsis_ews.data import load_dataset
    # renvoyer le résultat : charger les séjours sélectionnés
    return load_dataset([synth_dir])
