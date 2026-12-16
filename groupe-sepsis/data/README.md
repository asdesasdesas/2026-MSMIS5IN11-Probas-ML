# Données — provenance, licence, téléchargement

## Source
**PhysioNet/Computing in Cardiology Challenge 2019** — *Early Prediction of Sepsis from Clinical Data*.
- Page du projet : https://physionet.org/content/challenge-2019/
- Référence : Reyna M.A. et al., *Early Prediction of Sepsis From Clinical Data: The PhysioNet/Computing in Cardiology Challenge 2019*, Critical Care Medicine, 48(2), 2020.
- Citation PhysioNet : Goldberger A. et al., *PhysioBank, PhysioToolkit, and PhysioNet*, Circulation 101(23), 2000.
- Accès ouvert (données **déjà dé-identifiées**) ; licence indiquée sur la page du projet (CC BY 4.0, version 1.0.0).

## Contenu
- 2 hôpitaux : `training_setA` (20 336 séjours) et `training_setB` (20 000 séjours), un fichier `.psv` (séparateur `|`) par séjour.
- Une ligne = une heure ; 40 variables (8 signes vitaux, 26 biologies, 6 démographiques/temps) + `SepsisLabel`.
- `SepsisLabel = 1` à partir de **t_sepsis − 6 h** (t_sepsis = début clinique selon Sepsis-3). Beaucoup de valeurs manquantes (biologies > 90 % NaN).

## Téléchargement (rien n'est committé)
Les données sont téléchargées depuis le stockage public AWS de PhysioNet (accès ouvert, aucun compte requis), avec l'outil AWS CLI.

```powershell
# 1. avec le .venv activé : installer l'outil (une seule fois) et vérifier
python -m pip install awscli
aws --version

# 2. depuis le dossier groupe-sepsis : télécharger et vérifier
python data/download_data.py
```

Le script lance l'équivalent de :
```powershell
aws s3 sync --no-sign-request s3://physionet-open/challenge-2019/1.0.0/training/ data/raw/
```
puis compare le nombre de fichiers `.psv` aux effectifs officiels (20 336 et 20 000). Il reprend où il s'est arrêté si la connexion coupe. Pour vérifier sans télécharger : `python data/download_data.py --check-only`.

Important : installer `awscli` dans le même environnement Python que celui qui lance le script (le `.venv` activé), sinon `aws` échoue avec `No module named 'awscli'`.

Résultat attendu : `data/raw/training_setA/` et `data/raw/training_setB/`, un fichier `.psv` par séjour.

Alternative si AWS CLI est indisponible : `wget -r -N -c -np https://physionet.org/files/challenge-2019/1.0.0/training/` (les URL `.zip` d'anciennes versions du script renvoient des erreurs 404 et ne sont plus utilisées).

`data/raw/` est dans `.gitignore` (vérifié avec `git check-ignore -v data/raw` et `git status`).

## Données synthétiques (tests et plan B hors-ligne)
`python -m sepsis_ews synth --out data/synthetic --n 600` génère des séjours **fictifs** au même format.
Ils servent uniquement à vérifier le code ; **aucun résultat du rapport ne doit en provenir**.

## Plan B (si manque de temps ou de mémoire)
`--max-patients 5000` (sous-échantillon aléatoire) ou `--data data/raw/training_setA` (un seul hôpital).

## Vérifications avant l'entraînement
- Vérifier que les fichiers `.psv` sont bien présents sous `data/raw/` et que les dossiers des deux hôpitaux sont distincts.
- Le chargeur contrôle les 41 colonnes, les labels binaires, les séjours non vides et la continuité de la grille horaire `ICULOS`. La variable cible ne fait pas partie des caractéristiques d'entrée.
- Les mesures sont irrégulièrement disponibles sur une grille horaire régulière : le report des dernières valeurs ne doit jamais utiliser une mesure future. Certaines variables restent inconnues jusqu'à leur première mesure.
- Le statut septique d'un séjour correspond à la présence d'au moins un label positif. La convention de début clinique reconstruit est le premier label positif + 6 heures ; ne pas l'assimiler à une heure de diagnostic observée indépendamment.
- Le résumé `dataset` de `metrics.json` donne le nombre de séjours, de lignes, la prévalence patient, la fréquence des labels positifs, les effectifs par hôpital et les fractions manquantes. Les deux membres utilisent la même provenance et documentent leur échantillon.

## État de la validation réelle
| Élément | Valeur observée dans cette version |
|---|---|
| Téléchargement PhysioNet | Réussi le 16/12/2026 : 20 336 (A) + 20 000 (B) = 40 336 fichiers `.psv`, comptés sur une machine du groupe |
| Nombre de séjours et lignes chargés | À mesurer |
| Prévalence patient et horaire | À mesurer |
| Valeurs manquantes par variable | À mesurer |
| Durée médiane de séjour | À mesurer |

Les valeurs chiffrées de la description générale sont des indications du jeu source et non des mesures effectuées par le groupe. Aucun séjour réel ou synthétique, cache, poids de modèle ou archive téléchargée n'est livré. La licence des données ne dispense pas de respecter la consigne du professeur de ne pas redistribuer les fichiers téléchargés. Pour la démonstration enregistrée, utiliser uniquement les informations autorisées et ne pas publier les exports patient par patient.
