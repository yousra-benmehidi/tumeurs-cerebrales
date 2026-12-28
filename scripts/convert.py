"""Étape 2 : normalisation et conversion vers le format de chaque modèle.

Règles de la section 3 :
- z-score calculé sur le VOLUME du patient (toutes ses coupes), pas coupe par coupe ;
- polygones pour YOLO, format COCO pour Mask R-CNN ;
- coupes sans tumeur listées à part, pour mesurer les faux positifs.
"""

import numpy as np


def normalize_volume(volume: np.ndarray) -> np.ndarray:
    """Z-score d'un volume (coupes, H, W, canaux). Prévoir le cas d'un écart-type nul."""
    raise NotImplementedError("TODO")


def mask_to_yolo(mask: np.ndarray) -> list[str]:
    """Une ligne « classe x1 y1 x2 y2 ... » par région, coordonnées entre 0 et 1."""
    raise NotImplementedError("TODO")


def masks_to_coco(masks: dict[str, np.ndarray]) -> dict:
    """Dictionnaire COCO : images, annotations, categories."""
    raise NotImplementedError("TODO")


def main() -> None:
    raise NotImplementedError("TODO")


if __name__ == "__main__":
    main()
