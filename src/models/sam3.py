"""Étape 3 : SAM 3 sans ajustement, guidé par des boîtes."""

from pathlib import Path


def save_raw_masks(weights: Path, split: str, boxes: str, out_dir: Path) -> None:
    """Enregistre les sorties brutes (.npy).

    boxes : « verite » (boîte de la vérité terrain), puis « yolo » (boîte prédite).
    """
    raise NotImplementedError("TODO")
