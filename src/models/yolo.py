"""Étape 3 : YOLO-seg (Ultralytics), modèle de référence obligatoire."""

from pathlib import Path


def train(data_yaml: Path, epochs: int, seed: int) -> Path:
    """Ajustement fin depuis les poids COCO. Renvoie le chemin des meilleurs poids."""
    raise NotImplementedError("TODO")


def save_raw_masks(weights: Path, split: str, out_dir: Path) -> None:
    """Enregistre masques bruts ET probabilités (.npy) pour ne jamais ré-inférer."""
    raise NotImplementedError("TODO")
