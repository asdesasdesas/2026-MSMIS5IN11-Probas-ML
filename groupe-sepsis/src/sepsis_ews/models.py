# documenter le rôle de ce module ou de cette méthode
"""Modèles : baseline gradient boosting (MVP)."""
# importer annotations depuis __future__
from __future__ import annotations

# importer numpy
import numpy as np
# importer pandas
import pandas as pd
# importer histgradientboostingclassifier depuis sklearn ensemble
from sklearn.ensemble import HistGradientBoostingClassifier



# définir la classe gradientboosting et regrouper ses méthodes
class GradientBoosting:
    """Gradient boosting sur toutes les caractéristiques (NaN gérés nativement).

    kind="hgb" : HistGradientBoostingClassifier (scikit-learn) ; kind="lgbm" : LightGBM si installé.
    """

    # définir name : initialiser avec 'gbm'
    name = "gbm"

    # définir __init__ : recevoir les paramètres self, kind, seed, pos_weight, max_iter, columns
    def __init__(self, kind: str = "hgb", seed: int = 0, pos_weight: float = 5.0, max_iter: int = 300,
                 # compléter le calcul ou les paramètres précédents avec columns: list[str] | none = none)
                 columns: list[str] | None = None):
        # mémoriser le type de boosting la graine le poids de classe et le nombre d’itérations
        self.kind, self.seed, self.pos_weight, self.max_iter = kind, seed, pos_weight, max_iter
        # conserver la liste éventuelle des caractéristiques pour l’ablation
        self.columns = columns
        # prévoir un emplacement pour le modèle avant son entraînement
        self.model = None

    # définir _make : recevoir les paramètres self
    def _make(self):
        # vérifier la condition self kind == 'lgbm' avant d’exécuter ce bloc
        if self.kind == "lgbm":
            # essayer les opérations suivantes en prévoyant les erreurs
            try:
                # importer lightgbm
                import lightgbm as lgb
            # traiter l’exception importerror
            except ImportError as e:  # pragma: no cover
                # signaler une erreur : importerror('pip install lightgbm pour utiliser --gbm lgbm')
                raise ImportError("pip install lightgbm pour utiliser --gbm lgbm") from e
            # renvoyer le résultat : appeler lgbmclassifier avec les paramètres indiqués
            return lgb.LGBMClassifier(n_estimators=self.max_iter, learning_rate=0.05, num_leaves=31,
                                      
                                      subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                                      
                                      reg_lambda=1.0, random_state=self.seed, verbose=-1)
        
        return HistGradientBoostingClassifier(max_iter=self.max_iter, learning_rate=0.06, max_leaf_nodes=31,
                                              
                                              l2_regularization=1.0, min_samples_leaf=40,
                                              
                                              random_state=self.seed, early_stopping=False)

    # définir fit : ajuster le modèle ou le transformateur
    def fit(self, X: pd.DataFrame, y, **kw):
        
        self.columns = self.columns or list(X.columns)
        
        y = np.asarray(y)
        
        w = np.where(y == 1, self.pos_weight, 1.0)
        
        self.model = self._make()
       
        self.model.fit(X[self.columns], y, sample_weight=w)
    
        return self

    # définir score : calculer les scores du modèle
    def score(self, X: pd.DataFrame) -> np.ndarray:

        return self.model.predict_proba(X[self.columns])[:, 1]
