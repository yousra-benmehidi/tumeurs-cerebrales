"""Étape 3 : Mask R-CNN (torchvision, maskrcnn_resnet50_fpn_v2)."""

from pathlib import Path


def train(coco_json: Path, epochs: int, seed: int) -> Path:
    """Ajustement fin depuis les poids COCO. Renvoie le chemin des meilleurs poids."""
    raise NotImplementedError("TODO")


def save_raw_masks(weights: Path, split: str, out_dir: Path) -> None:
    """Enregistre masques bruts ET probabilités (.npy) pour ne jamais ré-inférer."""
    raise NotImplementedError("TODO")
