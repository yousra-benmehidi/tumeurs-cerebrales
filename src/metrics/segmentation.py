"""Étape 4 : métriques de la section 7. pred et truth sont des masques booléens (H, W)."""

import numpy as np


def dice(pred: np.ndarray, truth: np.ndarray) -> float:
    """Convention écrite : 1 si les deux masques sont vides."""
    raise NotImplementedError("TODO")


def iou(pred: np.ndarray, truth: np.ndarray) -> float:
    """Même convention que le Dice."""
    raise NotImplementedError("TODO")


def pixel_scores(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Sensibilité, spécificité et précision par pixel."""
    raise NotImplementedError("TODO")


def lesion_sensitivity(pred: np.ndarray, truth: np.ndarray) -> float:
    """Part des tumeurs détectées : le garde-fou du projet.

    À décider et à noter dans le journal : à partir de quel recouvrement une lésion est détectée ?
    """
    raise NotImplementedError("TODO")


def hd95(pred: np.ndarray, truth: np.ndarray, spacing_mm: float) -> float:
    """NaN si un masque est vide : ces cas sont exclus du HD95 et COMPTÉS dans le tableau."""
    raise NotImplementedError("TODO")


def false_islands(pred: np.ndarray, truth: np.ndarray) -> int:
    """Nombre de composantes prédites qui ne touchent aucune tumeur réelle."""
    raise NotImplementedError("TODO")
