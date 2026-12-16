"""télécharge le jeu physionet/computing in cardiology challenge 2019 dans data/raw/

source : stockage public aws de physionet (accès ouvert, sans compte, licence cc by 4.0)
  s3://physionet-open/challenge-2019/1.0.0/training/
le téléchargement passe par l'outil aws cli (commande aws s3 sync) :
  - il reprend là où il s'est arrêté si la connexion coupe
  - il ne retélécharge pas les fichiers déjà présents

ne pas committer data/raw/ (ignoré par .gitignore) : seul ce script est versionné

usage (depuis le dossier groupe-sepsis) :
  python data/download_data.py                  télécharge puis vérifie
  python data/download_data.py --check-only     vérifie seulement les fichiers déjà présents

prérequis : aws cli installé dans l'environnement python actif (le .venv activé) :
  python -m pip install awscli
si aws est installé ailleurs (hors .venv), il ne trouve pas son module python et échoue
"""
# permettre les annotations de type modernes
from __future__ import annotations

# lire les arguments de la ligne de commande
import argparse
# vérifier si l'outil aws existe dans le terminal
import shutil
# lancer la commande aws depuis python
import subprocess
# quitter le programme avec un code de retour
import sys
# manipuler les chemins de fichiers
from pathlib import Path

# adresse du dossier d'entraînement dans le stockage public physionet
S3_SOURCE = "s3://physionet-open/challenge-2019/1.0.0/training/"

# nombre de séjours attendu par hôpital (valeurs officielles du jeu, vérifiées sur nos ordinateurs)
EXPECTED = {"training_setA": 20336, "training_setB": 20000}


# compter les fichiers psv d'un dossier d'hôpital
def count_psv(folder: Path) -> int:
    # si le dossier n'existe pas, il y a zéro fichier
    if not folder.exists():
        return 0
    # compter tous les fichiers dont l'extension est .psv
    return sum(1 for _ in folder.glob("*.psv"))


# comparer les nombres de fichiers trouvés avec les nombres attendus
def verify(dest: Path) -> bool:
    # supposer que tout est correct tant qu'on n'a pas trouvé d'écart
    ok = True
    # parcourir les deux hôpitaux
    for name, expected in EXPECTED.items():
        # compter les fichiers réellement présents
        found = count_psv(dest / name)
        # afficher le résultat de la comparaison
        status = "ok" if found == expected else "ECART"
        print(f"{name} : {found} fichiers psv (attendu {expected}) -> {status}")
        # signaler l'écart pour que le programme renvoie une erreur
        if found != expected:
            ok = False
    # renvoyer le résultat global
    return ok


# lancer le téléchargement avec aws s3 sync
def download(dest: Path) -> int:
    # chercher le chemin complet de aws (sous windows c'est un fichier aws.cmd, pas aws.exe)
    aws_path = shutil.which("aws")
    # vérifier que l'outil aws est installé
    if aws_path is None:
        print("erreur : la commande aws est introuvable", file=sys.stderr)
        print("installer avec : python -m pip install awscli (venv activé)", file=sys.stderr)
        print("puis vérifier avec : aws --version", file=sys.stderr)
        return 1
    # créer le dossier de destination si besoin
    dest.mkdir(parents=True, exist_ok=True)
    # construire la commande (--no-sign-request = accès public sans compte aws)
    cmd = [aws_path, "s3", "sync", "--no-sign-request", S3_SOURCE, str(dest)]
    # afficher la commande pour que le téléchargement soit traçable
    print("commande :", " ".join(cmd))
    # lancer la commande et attendre la fin
    result = subprocess.run(cmd)
    # renvoyer le code de retour d'aws (0 = succès)
    return result.returncode


# point d'entrée du script
def main() -> int:
    # définir les options de la ligne de commande
    ap = argparse.ArgumentParser(description="télécharge et vérifie physionet challenge 2019")
    # dossier où ranger les données
    ap.add_argument("--dest", default="data/raw", help="dossier de destination (défaut : data/raw)")
    # option pour ne rien télécharger et seulement compter
    ap.add_argument("--check-only", action="store_true", help="vérifier sans télécharger")
    # lire les arguments saisis
    args = ap.parse_args()
    # transformer le texte en chemin
    dest = Path(args.dest)
    # télécharger sauf si on demande seulement la vérification
    if not args.check_only:
        code = download(dest)
        # arrêter si aws a échoué
        if code != 0:
            print(f"téléchargement échoué (code {code})", file=sys.stderr)
            return code
    # vérifier les nombres de fichiers
    if verify(dest):
        print("vérification réussie : 40336 séjours présents")
        return 0
    # signaler un jeu incomplet
    print("vérification échouée : relancer le script (la synchronisation reprend où elle s'est arrêtée)", file=sys.stderr)
    return 2


# lancer main seulement si le fichier est exécuté directement
if __name__ == "__main__":
    raise SystemExit(main())
