# D5 — Alerte précoce de sepsis en réanimation

> MSMIS5IN11 · EPF · IA probabiliste, théorie des jeux et machine learning · 2026-2027
> Dossier `groupe-sepsis/` à placer à la racine du fork du cours. Conserver un seul dossier de groupe.

## Membres et sujet
| Membre | GitHub | Rôle principal |
|---|---|---|
| Membre 1 | @pseudo1 | Baselines, caractéristiques temporelles, ablation, validation de l’utilité |
| Membre 2 | @pseudo2 | Gradient boosting, calibration, généralisation, analyse et explication des erreurs |

(Identifier les membres **uniquement** par leur @pseudo GitHub. Détail de la répartition : voir [Répartition du travail](#répartition-du-travail).)

**Identifiant du catalogue :** D5.

**MVP :** imputation causale, caractéristiques glissantes et gradient boosting supervisé, comparé à deux baselines sur PhysioNet 2019.

**Sujet** : détecter tôt un sepsis chez des patients de réanimation à partir de signes vitaux et de biologies mesurés de façon irrégulière et incomplète, et évaluer l'alerte avec une métrique qui récompense l'**anticipation**.

## Problématique
> Peut-on déclencher une alerte de sepsis assez tôt (idéalement ~6 h avant le début clinique) sans noyer les soignants sous les fausses alertes, malgré des données très manquantes ?

Questions mesurées : (1) le gradient boosting bat-il une règle SIRS et une régression logistique ? (2) quelle anticipation et quelle charge d'alertes au seuil optimal ? (3) les probabilités sont-elles calibrées ? (4) quelles variables expliquent une alerte, et qui sont les faux positifs ? (5) le modèle généralise-t-il d'un hôpital à l'autre ?

## Données
PhysioNet/Computing in Cardiology Challenge 2019 (accès ouvert, ~40 000 séjours, 2 hôpitaux). Provenance, licence et téléchargement : [`data/README.md`](data/README.md). Rien n'est committé : `python data/download_data.py`.

## Architecture
```
 .psv (1 ligne = 1 heure) ──► data.py ──► features.py ──► models.py ──► seuil (validation) ──► metrics.py
                               │            │                │                                   │
                       split par patient    imputation       baselines : SIRS, logreg            utilité officielle,
                       (stratifié)          causale +        MVP : gradient boosting             AUROC/AUPRC, anticipation,
                                            fenêtres 6 h                                         charge d'alertes, IC bootstrap
                                                                 └► calibration.py · explain.py · analysis.py (extensions)
```
| Fichier | Rôle |
|---|---|
| `src/sepsis_ews/data.py` | chargement `.psv`, validation du schéma, split patient / hôpital, plan B (`--max-patients`) |
| `features.py` | report de la dernière valeur (imputation causale), temps depuis la dernière mesure, stats glissantes 6 h, SIRS, indice de choc |
| `utility.py` | **score d'utilité du challenge** (port local + version vectorisée, vérifiées entre elles ; comparaison indépendante séparée) |
| `models.py` | `SirsRule`, `LogisticBaseline`, `GradientBoosting` (scikit-learn ; LightGBM optionnel) |
| `metrics.py` | AUROC/AUPRC, utilité, délai d'anticipation, épisodes d'alerte, **bootstrap par patient** |
| `calibration.py` | calibration isotonique, Brier, ECE, diagramme de fiabilité |
| `explain.py` | explication locale d'une alerte par occlusion de groupes de variables |
| `analysis.py` | analyse des faux positifs |
| `pipeline.py` / `cli.py` | orchestration, figures, `metrics.json`, démo patient |

Choix de conception clés :
- **Causalité** : aucune caractéristique à l'heure *t* n'utilise l'avenir (test `test_no_future_leakage`).
- **Pas de fuite patient** : train / validation / test séparés **par patient**, stratifiés sur le sepsis.
- **Seuil choisi sur la validation uniquement**, jamais sur le test.
- Les variables jamais mesurées restent `NaN` (le GBM les gère nativement) — on ne fabrique pas de valeurs.

## Installation
```bash
python -m venv .venv && source .venv/bin/activate      # Windows : .venv\Scripts\activate
pip install -r requirements.txt && pip install -e .
cp .env.example .env                                    # optionnel ; exporter les variables souhaitées
```
Python 3.13 recommandé (versions numériques testées sous 3.13.5). Les variables d’environnement sont lues par le système, le fichier `.env` n’est pas chargé automatiquement. Les valeurs par défaut suffisent pour la plupart des exécutions. Ne jamais committer `.env`. Aucun GPU ni API externe requis. (Optionnel : `pip install lightgbm==4.6.0`, puis `--gbm lgbm`.)

## Tests
```bash
python -m pytest -q
```
Couverture : cohérence de nos deux implémentations de l'utilité (patient par patient), absence de fuite temporelle, split par patient, épisodes/anticipation, calibration, pipeline de bout en bout, mode inter-hôpitaux. Voir `docs/VALIDATION.md` pour les sorties réellement obtenues et le contrôle de non-régression après ajout des commentaires. Rejouer sur vos machines (exigence : « tests exécutables et leur résultat »).

## Résultats et évaluation

### Protocole fixé avant les expériences
Le découpage standard utilise 60 % des séjours pour l'entraînement, 20 % pour la validation et 20 % pour le test, avec stratification sur le statut septique du séjour. La graine par défaut est 42. Les modèles sont ajustés sur l'entraînement ; le seuil est choisi en maximisant l'utilité sur la validation. Le test sert uniquement à l'évaluation finale. La fenêtre principale de 6 h est fixée a priori ; les variantes 3 h et 12 h sont exploratoires. Les deux baselines servent à mesurer l'apport du gradient boosting : la règle SIRS sans entraînement et la régression logistique supervisée sur un jeu réduit de variables.

L'AUROC et la précision moyenne (AP, rapportée comme AUPRC) évaluent les scores au niveau des observations horaires. L'utilité normalisée tient compte du moment des alertes. Le délai principal est calculé uniquement chez les patients détectés entre −12 h et +3 h autour du début clinique reconstruit. La sensibilité patient et la charge d'alertes doivent être lues ensemble avec ce délai afin de ne pas masquer les sepsis manqués. Les intervalles de confiance sont obtenus par bootstrap des patients, avec 200 rééchantillonnages par défaut. La comparaison d'utilité avec les baselines est appariée.

### Validation technique (séjours fictifs)
La version commentée a passé 41 tests sur 41 en 9,31 s sur Linux avec Python 3.13.5. Le pipeline a également fonctionné sur 160 séjours fictifs, avec 10 266 lignes horaires et 152 caractéristiques. Les quatre configurations (principale, 3 h, 12 h, inter-hôpitaux), le notebook et la démonstration ont été exécutés sur des données synthétiques lors de la validation de la version précédente. Cette vérification ne mesure pas l'efficacité clinique.

### Résultats scientifiques (PhysioNet)
**État : non mesurés dans cette archive.** Le téléchargement réel et les expériences restent à réaliser sur les machines du groupe. Remplir les tableaux à partir des fichiers `metrics.json` et `summary.md` des exécutions réelles. Indiquer l'échantillon exact, le découpage, la graine et les paramètres ; ne rien recopier d'une exécution synthétique.

| Modèle | AUROC | AUPRC | Utilité normalisée (IC95 %) | Sensibilité (fenêtre −12 h/+3 h) | Avance médiane (h) | Épisodes / patient-jour |
|---|---|---|---|---|---|---|
| Règle SIRS | à mesurer | à mesurer | à mesurer | à mesurer | à mesurer | à mesurer |
| Régression logistique | à mesurer | à mesurer | à mesurer | à mesurer | à mesurer | à mesurer |
| Gradient boosting | à mesurer | à mesurer | à mesurer | à mesurer | à mesurer | à mesurer |
| GBM calibré | à mesurer | à mesurer | à mesurer | à mesurer | à mesurer | à mesurer |

### Analyses à compléter après les expériences

| Expérience | Question à vérifier | Sorties à utiliser | État |
|---|---|---|---|
| E1 | Quelles variables sont les plus manquantes ? | `dataset`, `missingness.png` | À réaliser sur PhysioNet |
| E2 | Le GBM apporte-t-il un gain par rapport aux deux baselines ? | `models`, `paired_utility_vs_baselines`, `roc_pr.png` | À mesurer |
| E3 | Les caractéristiques et fenêtres temporelles apportent-elles un gain ? | `ablation`, `ablation.png`, `comparison.json` | À mesurer |
| E4 | Quel compromis entre utilité, anticipation et charge ? | `utility_vs_threshold.png`, `lead_time.png`, `models` | À mesurer |
| E5 | Le modèle généralise-t-il de l'hôpital A vers B ? | `hospital_A_B/metrics.json` | À mesurer |
| E6 | Que révèle l'analyse des erreurs et de la calibration ? | `errors`, `false_positives`, `calibration.png`, `explained_alerts.csv` | À mesurer |

Le score sur le test n'est jamais utilisé pour choisir le seuil. La courbe d'utilité sur le test est une visualisation descriptive du compromis, non un outil de réglage. Dans l'analyse inter-hôpitaux, préciser que les populations de test diffèrent et que l'écart de performance n'isole pas à lui seul un effet causal de l'hôpital.

À commenter : apport vs baselines, ablation des familles, compromis anticipation / charge d'alertes, calibration (Brier/ECE avant-après), cross-hôpital, faux positifs, explications. Pour situer vos chiffres, citez les scores publiés dans Reyna et al. (2020) avec leur valeur exacte et précisez que votre jeu de test est un sous-ensemble du jeu public d'entraînement, donc non comparable à l'identique au jeu de test caché du challenge.

## Limites
- Données rétrospectives de 2 hôpitaux américains ; label dérivé de Sepsis-3 (pas de vérité terrain clinique absolue).
- Le score d'utilité fixe des coefficients arbitraires (−0,05 / −2) : ce n'est pas un coût clinique réel ; le seuil optimal dépend de la tolérance aux alertes du service.
- Pas d'essai prospectif, pas de validation externe hors des deux hôpitaux ; risque de dérive de distribution.
- L'explication par occlusion ignore les interactions entre variables (≠ valeurs de Shapley).
- Valeurs manquantes : le *schéma* de mesure peut lui-même être informatif (un prélèvement signale une inquiétude clinique) → risque de capter des pratiques plutôt que la physiologie.
- Extension non réalisée par défaut : modèle séquentiel (GRU/TCN). Les caractéristiques glissantes en tiennent lieu ; à ajouter en comparaison si le temps le permet.

## Répartition du travail
Répartition prévisionnelle pour deux personnes, à confirmer avec les pseudos et contributions effectives :

| Membre | Axe IA et expérimentation | Validation |
|---|---|---|
| @pseudo1 | Règle SIRS et régression logistique ; caractéristiques temporelles ; ablation et fenêtres 3/6/12 h ; exploration des données | Tests données/caractéristiques, baselines, score d'utilité officiel et seuil |
| @pseudo2 | Gradient boosting ; calibration ; transfert inter-hôpitaux ; analyse et explication des erreurs | Tests du pipeline, métriques patient, calibration, bootstrap et reproductibilité du GBM |
| Ensemble | Comparaison des trois modèles, interprétation clinique, installation et téléchargement, exécution finale, rédaction et slides | Relecture croisée, tests complets sur les deux PC, démo et PR |

Les tâches sont des responsabilités à réaliser, pas des contributions déjà effectuées. Voir [`docs/PLAN_TRAVAIL.md`](docs/PLAN_TRAVAIL.md) pour les commandes, les livrables et la répartition détaillée.

## Coût et plan B
Le pipeline fonctionne sur CPU et ne nécessite ni GPU ni service payant. Le temps et la mémoire dépendent du nombre de séjours, du nombre de caractéristiques, des itérations de boosting et du nombre de rééchantillonnages. Les durées et la taille mémoire des caractéristiques sont exportées dans `metrics.json` ; le pic RAM réel doit être relevé sur les machines du groupe. En cas de manque de RAM, commencer avec 3 000 séjours puis augmenter ou utiliser un seul hôpital en indiquant clairement le périmètre. En cas d'indisponibilité réseau, préparer une démonstration enregistrée sur un séjour de test et conserver les résultats pré-calculés localement. Un jeu synthétique peut uniquement servir de preuve de fonctionnement technique.

## Licences
- Code : MIT (comme le dépôt du cours). Données PhysioNet : voir `data/README.md` (CC BY 4.0, version 1.0.0). Bibliothèques principales : NumPy, pandas, scikit-learn, joblib (BSD) ; Matplotlib (licence de type PSF) ; LightGBM facultatif (MIT). Voir les licences des versions installées.

## Références
1. Reyna M.A., Josef C.S., Jeter R. et al. *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019.* Critical Care Medicine 48(2):210-217, 2020.
2. Goldberger A.L. et al. *PhysioBank, PhysioToolkit, and PhysioNet.* Circulation 101(23), 2000.
3. Singer M. et al. *The Third International Consensus Definitions for Sepsis and Septic Shock (Sepsis-3).* JAMA 315(8), 2016.
4. Notebooks CoursIA : ML-05-TimeSeries-Python, ML-09-Anomaly-Detection-Python (https://github.com/jsboige/CoursIA).


## Protocole complémentaire et reproductibilité
Les scores AP (`average_precision_score`) sont rapportés comme AUPRC au sens de l'average precision, non comme intégrale trapézoïdale. Le délai principal est celui de la première alerte dans la fenêtre −12/+3 h, chez les patients détectés dans cette fenêtre. La première alerte brute (avant +3 h) est aussi conservée. La charge inclut les épisodes par patient et par patient-jour ; le regroupement n'est pas une suppression d'alertes dans le score officiel. Les seuils de la règle SIRS vont de 0 à 4 ; le seuil d'inaction est supérieur à 4 pour SIRS et supérieur à 1 pour les probabilités, pour rester inactif sur le test. Les probabilités sont des scores pondérés, non des risques cliniques validés. La calibration utilise deux sous-ensembles patients distincts de validation si possible ; le repli exploratoire est explicitement signalé. L'arrêt anticipé interne du HGB est désactivé pour éviter un découpage par ligne. Le temps de calcul et la taille mémoire des caractéristiques sont enregistrés (pas le pic RAM du processus).

Les expériences de fenêtres sont exploratoires ; fixer la fenêtre sur validation avant toute conclusion confirmatoire sur test. Voir `docs/PLAN_TRAVAIL.md` et `docs/VALIDATION.md`. Le script `scripts/verify_official.py` nécessite une copie locale du [code officiel](https://github.com/physionetchallenges/evaluation-2019/blob/master/evaluate_sepsis_score.py), téléchargée et vérifiée par le groupe. Il ne fait pas partie des tests hors ligne.

Les versions principales sont figées dans `requirements.txt` ; installation vierge Windows et dépendances transitives restent à vérifier. Les figures et résultats réels doivent être produits sur les données PhysioNet ; `--source physionet` est une déclaration du groupe et non une certification d’origine. Pour éviter le mélange, les données synthétiques générées sont marquées et refusées sous cette déclaration.

Ce projet est un démonstrateur rétrospectif pédagogique : il ne constitue pas un dispositif clinique et ne doit pas servir à prendre des décisions de soins.

## Lecture du code
Les fichiers Python de `src/`, `tests/`, `data/`, `scripts/`, `slides/` et les cellules de code du notebook contiennent des commentaires pédagogiques en français. Pour comprendre le projet, commencer par `config.py`, `data.py`, `features.py`, puis `models.py`, `utility.py`, `metrics.py` et enfin `pipeline.py`. Les commentaires expliquent les opérations sans modifier le comportement du code. Les chaînes de documentation, chaînes multilignes, identifiants et directives d'outillage sont conservés. Les deux membres doivent relire les commentaires et pouvoir justifier chaque choix scientifique.
