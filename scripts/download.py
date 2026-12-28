"""Télécharge le jeu Kaggle LGG MRI Segmentation (~750 Mo) dans data/raw/. Aucun compte requis.

    python scripts/download.py

Un téléchargement interrompu reprend là où il s'était arrêté.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import DATA_DIR

RAW = DATA_DIR / "raw"
ARCHIVE = RAW / "lgg-mri-segmentation.zip"

# Version 2, la dernière en date. La somme MD5 garantit que toute l'équipe a les mêmes données.
URL = "https://www.kaggle.com/api/v1/datasets/download/mateuszbuda/lgg-mri-segmentation?datasetVersionNumber=2"
MD5 = "27573a47a80f84a539ae637e37f6dd68"


def md5(path: Path) -> str:
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "md5").hexdigest()


def fetch(url: str, target: Path) -> None:
    done = target.stat().st_size if target.exists() else 0
    headers = {"User-Agent": "Mozilla/5.0"} | ({"Range": f"bytes={done}-"} if done else {})
    with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=60) as response:
        if response.status != 206:  # le serveur renvoie le fichier depuis le début
            done = 0
        total = done + int(response.headers.get("Content-Length", 0))
        with open(target, "ab" if done else "wb") as out:
            while chunk := response.read(1 << 20):
                out.write(chunk)
                done += len(chunk)
                print(f"\r{done >> 20}/{total >> 20} Mo", end="", flush=True)
    print()


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    if ARCHIVE.exists() and md5(ARCHIVE) == MD5:
        print(f"Déjà présent : {ARCHIVE}")
        return
    partial = ARCHIVE.with_name(ARCHIVE.name + ".part")
    if not (partial.exists() and md5(partial) == MD5):
        fetch(URL, partial)
        if md5(partial) != MD5:
            partial.unlink()
            sys.exit("Somme MD5 incorrecte : relancer le script")
    partial.replace(ARCHIVE)
    print(f"Données dans {ARCHIVE}")


if __name__ == "__main__":
    main()
