"""Étape 3 : YOLO-seg (Ultralytics), modèle de référence obligatoire.

Entraîner, puis enregistrer les masques bruts :
    python -m src.models.yolo train
    python -m src.models.yolo masks --split val

Sorties dans results/predictions/yolo/<split>/, deux fichiers par coupe :
    <coupe>_proba.npy : probabilité de tumeur par pixel, entre 0 et 1
    <coupe>_mask.npy  : masque brut (True = tumeur), c'est-à-dire proba > 0,5
"""

import argparse
from pathlib import Path

import numpy as np
import torch
from ultralytics import YOLO
from ultralytics.models.yolo.segment import SegmentationPredictor
from ultralytics.utils.ops import crop_mask

from src import DATA_DIR, RESULTS_DIR, SEED

BASE_WEIGHTS = "yolo11s-seg.pt"  # poids COCO, téléchargés au premier lancement
IMAGE_SIZE = 512  # les coupes de 256 px sont agrandies deux fois
MIN_SCORE = 0.25  # score minimal d'une détection (valeur par défaut d'Ultralytics)
BEST_WEIGHTS = RESULTS_DIR / "runs" / "yolo" / "weights" / "best.pt"


def write_data_yaml() -> Path:
    """Écrit le fichier qui indique à YOLO où sont les images et le nom de la classe."""
    path = DATA_DIR / "yolo.yaml"
    path.write_text(
        f'path: "{DATA_DIR.as_posix()}"\n'
        "train: images/train\nval: images/val\ntest: images/test\n"
        "names:\n  0: tumeur\n",
        encoding="utf-8",
    )
    return path


def train(data_yaml: Path, epochs: int, seed: int) -> Path:
    """Ajustement fin depuis les poids COCO. Renvoie le chemin des meilleurs poids."""
    model = YOLO(BASE_WEIGHTS)
    model.train(
        data=str(data_yaml),
        epochs=epochs,
        patience=20,  # arrêt si la validation ne progresse plus pendant 20 époques
        imgsz=IMAGE_SIZE,
        batch=16,
        seed=seed,
        project=str(RESULTS_DIR / "runs"),
        name="yolo",
        exist_ok=True,
        # Les 3 canaux sont des séquences IRM, pas des couleurs : on ne mélange pas les teintes.
        hsv_h=0.0,
        hsv_s=0.0,
    )
    return Path(model.trainer.best)


class ProbaPredictor(SegmentationPredictor):
    """Ultralytics ne renvoie que des masques oui/non : on garde aussi les probabilités."""

    def construct_result(self, pred, img, orig_img, img_path, proto):
        result = super().construct_result(pred, img, orig_img, img_path, proto)
        height, width = orig_img.shape[:2]
        proba = torch.zeros(height, width)
        if len(pred):
            # Masque d'une détection = somme des prototypes, pondérée par ses coefficients.
            scores = (pred[:, 6:] @ proto.float().flatten(1)).view(-1, *proto.shape[1:])
            scores = torch.nn.functional.interpolate(scores[None], (height, width), mode="bilinear")[0]
            # sigmoid donne une probabilité ; hors de la boîte détectée, elle vaut 0.
            probas = crop_mask(scores.sigmoid(), pred[:, :4])
            proba = probas.amax(dim=0).cpu()  # plusieurs détections : on garde la plus forte
        result.proba = proba.numpy()
        return result


def save_raw_masks(weights: Path, split: str, out_dir: Path) -> None:
    """Enregistre masques bruts ET probabilités (.npy) pour ne jamais ré-inférer."""
    out_dir.mkdir(parents=True, exist_ok=True)
    results = YOLO(weights).predict(
        source=str(DATA_DIR / "images" / split),
        predictor=ProbaPredictor,
        imgsz=IMAGE_SIZE,
        conf=MIN_SCORE,
        stream=True,  # une image à la fois, pour ne pas remplir la mémoire
        verbose=False,
    )
    total = detected = 0
    for result in results:
        name = Path(result.path).stem
        mask = result.proba > 0.5
        np.save(out_dir / f"{name}_proba.npy", result.proba.astype(np.float16))
        np.save(out_dir / f"{name}_mask.npy", mask)
        total += 1
        detected += bool(mask.any())
    print(f"{split} : {total} coupes enregistrées, dont {detected} avec une tumeur prédite -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "masks"])
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()

    if args.action == "train":
        print("Meilleurs poids :", train(write_data_yaml(), args.epochs, SEED))
    else:
        save_raw_masks(BEST_WEIGHTS, args.split, RESULTS_DIR / "predictions" / "yolo" / args.split)


if __name__ == "__main__":
    main()
