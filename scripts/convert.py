"""Étape 2 : normalisation et conversion vers le format de chaque modèle.

Lancer après split.py : python -m scripts.convert

Règles de la section 3 :
- z-score calculé sur le VOLUME du patient (toutes ses coupes), pas coupe par coupe ;
- polygones pour YOLO, format COCO pour Mask R-CNN ;
- coupes sans tumeur listées à part, pour mesurer les faux positifs.

Conversion 3D vers 2D : le jeu Kaggle fournit déjà des coupes 2D. On les regroupe par
patient pour calculer le z-score, puis on enregistre chaque coupe comme une image.

Sorties dans DATA_DIR : images/<split>/*.png, labels/<split>/*.txt, coco/<split>.json,
sans_tumeur.csv
"""

import csv
import json
import shutil
import zipfile

import cv2
import numpy as np

from src import DATA_DIR

Z_MAX = 5.0  # z-scores limités à [-5, 5] ; à 3, environ 8 % des pixels de tumeur (FLAIR) seraient coupés


def normalize_volume(volume: np.ndarray) -> np.ndarray:
    """Z-score d'un volume (coupes, H, W, canaux), avec une moyenne et un écart-type par canal."""
    volume = volume.astype(np.float64)  # float32 donnerait une moyenne faussée sur des millions de pixels
    mean = volume.mean(axis=(0, 1, 2))  # une valeur par canal, sur toutes les coupes
    std = volume.std(axis=(0, 1, 2))
    std[std == 0] = 1  # canal constant : évite une division par zéro
    return (volume - mean) / std


def to_uint8(volume: np.ndarray) -> np.ndarray:
    """Passe les z-scores en 0-255 : -5 devient 0, 0 devient 128, +5 devient 255."""
    volume = np.clip(volume, -Z_MAX, Z_MAX)
    return np.round((volume + Z_MAX) / (2 * Z_MAX) * 255).astype(np.uint8)


def find_regions(mask: np.ndarray) -> list[np.ndarray]:
    """Contour (points x, y en pixels) de chaque région du masque."""
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    # Un polygone a besoin d'au moins 3 points.
    return [contour.reshape(-1, 2) for contour in contours if len(contour) >= 3]


def mask_to_yolo(mask: np.ndarray) -> list[str]:
    """Une ligne « classe x1 y1 x2 y2 ... » par région, coordonnées entre 0 et 1."""
    height, width = mask.shape
    lines = []
    for region in find_regions(mask):
        points = region / [width, height]
        lines.append("0 " + " ".join(f"{value:.6f}" for value in points.flatten()))
    return lines


def masks_to_coco(masks: dict[str, np.ndarray]) -> dict:
    """Dictionnaire COCO : images, annotations, categories. Clés de masks : noms des coupes."""
    images, annotations = [], []
    for image_id, (name, mask) in enumerate(masks.items(), start=1):
        height, width = mask.shape
        # Une coupe sans tumeur figure dans images, sans aucune annotation.
        images.append({"id": image_id, "file_name": f"{name}.png", "width": width, "height": height})
        for region in find_regions(mask):
            x, y, box_width, box_height = cv2.boundingRect(region)
            filled = cv2.fillPoly(np.zeros((height, width), np.uint8), [region], 1)
            annotations.append(
                {
                    "id": len(annotations) + 1,
                    "image_id": image_id,
                    "category_id": 1,  # 0 est réservé au fond
                    "segmentation": [region.flatten().tolist()],
                    "bbox": [x, y, box_width, box_height],
                    "area": int(filled.sum()),
                    "iscrowd": 0,
                }
            )
    return {"images": images, "annotations": annotations, "categories": [{"id": 1, "name": "tumeur"}]}


def read_tif(archive: zipfile.ZipFile, path: str, flag: int) -> np.ndarray:
    """Lit une image directement dans le zip."""
    return cv2.imdecode(np.frombuffer(archive.read(path), np.uint8), flag)


def slice_number(path: str) -> int:
    """« ..._19960909_10_mask.tif » -> 10. Un nombre, pour que 2 passe avant 10."""
    return int(path.split("_")[-2])


def main() -> None:
    with open(DATA_DIR / "splits.csv", encoding="utf-8") as file:
        splits = {row["patient"]: row["split"] for row in csv.DictReader(file)}

    # Repartir de zéro : une ancienne image ne doit pas rester dans le mauvais ensemble.
    for folder in ["images", "labels"]:
        shutil.rmtree(DATA_DIR / folder, ignore_errors=True)
        for split in ["train", "val", "test"]:
            (DATA_DIR / folder / split).mkdir(parents=True)
    (DATA_DIR / "coco").mkdir(exist_ok=True)

    masks_by_split = {"train": {}, "val": {}, "test": {}}
    without_tumor = []
    total = 0
    with zipfile.ZipFile(DATA_DIR / "raw" / "lgg-mri-segmentation.zip") as archive:
        # Regrouper les masques par patient, comme dans split.py.
        masks_by_patient = {patient: [] for patient in splits}
        for path in archive.namelist():
            if path.startswith("kaggle_3m/") and path.endswith("_mask.tif"):
                patient = "_".join(path.split("/")[-1].split("_")[:3])
                masks_by_patient[patient].append(path)

        for patient, mask_paths in masks_by_patient.items():
            split = splits[patient]
            mask_paths.sort(key=slice_number)

            # Toutes les coupes du patient ensemble : c'est le volume.
            images = [read_tif(archive, p.replace("_mask.tif", ".tif"), cv2.IMREAD_COLOR) for p in mask_paths]
            volume = to_uint8(normalize_volume(np.stack(images)))

            for path, image in zip(mask_paths, volume):
                name = path.split("/")[-1].replace("_mask.tif", "")
                mask = read_tif(archive, path, cv2.IMREAD_GRAYSCALE) > 0

                # imencode puis write_bytes : cv2.imwrite échoue sous Windows si le chemin a des accents.
                (DATA_DIR / "images" / split / f"{name}.png").write_bytes(cv2.imencode(".png", image)[1].tobytes())
                # Coupe sans tumeur : fichier vide, YOLO comprend qu'il n'y a rien à trouver.
                (DATA_DIR / "labels" / split / f"{name}.txt").write_text("\n".join(mask_to_yolo(mask)))
                masks_by_split[split][name] = mask
                if not mask.any():
                    without_tumor.append([name, patient, split])
                total += 1

    for split, masks in masks_by_split.items():
        (DATA_DIR / "coco" / f"{split}.json").write_text(json.dumps(masks_to_coco(masks)), encoding="utf-8")

    with open(DATA_DIR / "sans_tumeur.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["image", "patient", "split"])
        writer.writerows(without_tumor)

    print(total, "coupes converties, dont", len(without_tumor), "sans tumeur")


if __name__ == "__main__":
    main()
