"""Étape 2 : contrôle visuel de 20 coupes avec leurs masques.

    python scripts/controle_coupes.py

1. Vérifie toutes les paires IRM / masque (masque présent, même taille, valeurs 0 ou 255).
2. Dessine 20 coupes avec tumeur, de 20 patients différents, dans DATA_DIR / "controle".
3. Crée results/controle_coupes.csv : la colonne « verdict » est à remplir à la main.

Les images restent dans le dossier de données : elles ne doivent jamais aller sur GitHub.
"""

import csv
import io
import random
import sys
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import DATA_DIR, SEED

ARCHIVE = DATA_DIR / "raw" / "lgg-mri-segmentation.zip"
FIGURES = DATA_DIR / "controle"
TABLE = ROOT / "results" / "controle_coupes.csv"
FLAIR = 1  # canaux : 0 = avant contraste, 1 = FLAIR, 2 = après contraste


def read(archive: zipfile.ZipFile, name: str) -> np.ndarray:
    return np.array(Image.open(io.BytesIO(archive.read(name))))


def patient_of(name: str) -> str:
    return "_".join(name.split("/")[-1].split("_")[:3])  # ex. TCGA_CS_4941


def check_pairs(archive: zipfile.ZipFile) -> tuple[dict[str, list[str]], int, list[str]]:
    """Renvoie les coupes avec tumeur par patient, le nombre de coupes et les problèmes."""
    names = {n for n in archive.namelist() if n.startswith("kaggle_3m/") and n.endswith(".tif")}
    images = sorted(n for n in names if not n.endswith("_mask.tif"))
    problems = [f"masque sans IRM : {n}" for n in sorted(names - set(images))
                if n.replace("_mask.tif", ".tif") not in names]
    with_tumor: dict[str, list[str]] = {}
    for i, name in enumerate(images, 1):
        if i % 200 == 0 or i == len(images):
            print(f"\r{i}/{len(images)} coupes vérifiées", end="", flush=True)
        mask_name = name.replace(".tif", "_mask.tif")
        if mask_name not in names:
            problems.append(f"IRM sans masque : {name}")
            continue
        image, mask = read(archive, name), read(archive, mask_name)
        if image.shape[:2] != mask.shape:
            problems.append(f"tailles différentes : {name}")
        elif not np.isin(mask, (0, 255)).all():
            problems.append(f"valeurs autres que 0 et 255 : {mask_name}")
        elif mask.any():
            with_tumor.setdefault(patient_of(name), []).append(name)
    print()
    return with_tumor, len(images), problems


def draw(archive: zipfile.ZipFile, names: list[str], first: int, path: Path) -> None:
    """Pour chaque coupe : l'IRM seule, puis l'IRM avec le contour du masque."""
    fig, axes = plt.subplots(5, 4, figsize=(13, 17))
    for ax in axes.flat:
        ax.axis("off")
    for i, name in enumerate(names):
        image, mask = read(archive, name), read(archive, name.replace(".tif", "_mask.tif"))
        left, right = axes.flat[2 * i], axes.flat[2 * i + 1]
        for ax in (left, right):
            ax.imshow(image[..., FLAIR], cmap="gray")
        right.contour(mask > 0, levels=[0.5], colors="red", linewidths=1.2)
        left.set_title(f"n° {first + i} : {patient_of(name)}", fontsize=10)
        right.set_title(f"masque : {(mask > 0).sum()} pixels", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def main() -> None:
    if TABLE.exists():
        sys.exit(f"{TABLE} existe déjà : le supprimer pour refaire le contrôle (les verdicts seront perdus)")
    with zipfile.ZipFile(ARCHIVE) as archive:
        with_tumor, count, problems = check_pairs(archive)
        print(f"{count} coupes, dont {sum(map(len, with_tumor.values()))} avec tumeur ; {len(problems)} problème(s)")
        for problem in problems[:20]:
            print(" -", problem)

        rng = random.Random(SEED)
        patients = rng.sample(sorted(with_tumor), min(20, len(with_tumor)))
        chosen = [rng.choice(with_tumor[p]) for p in patients]

        FIGURES.mkdir(parents=True, exist_ok=True)
        for start in range(0, len(chosen), 10):
            path = FIGURES / f"coupes_{start + 1:02d}_{min(start + 10, len(chosen)):02d}.png"
            draw(archive, chosen[start : start + 10], start + 1, path)
            print("Figure :", path)

        TABLE.parent.mkdir(exist_ok=True)
        # utf-8-sig et point-virgule : s'ouvre correctement dans Excel en français.
        with open(TABLE, "w", newline="", encoding="utf-8-sig") as file:
            writer = csv.writer(file, delimiter=";")
            writer.writerow(["numero", "coupe", "pixels_tumeur", "verdict", "remarque"])
            for i, name in enumerate(chosen, 1):
                area = int((read(archive, name.replace(".tif", "_mask.tif")) > 0).sum())
                writer.writerow([i, name.split("/")[-1], area, "", ""])
        print("À remplir :", TABLE)


if __name__ == "__main__":
    main()