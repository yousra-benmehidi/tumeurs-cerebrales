import numpy as np
from scipy import ndimage as ndi


def _prepare(pred: np.ndarray, truth: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Met les masques en True / False (accepte aussi 0/1 et 0/255) et vérifie leur taille."""
    pred, truth = np.asarray(pred) > 0, np.asarray(truth) > 0
    if pred.shape != truth.shape:
        raise ValueError(f"Tailles différentes : {pred.shape} et {truth.shape}")
    return pred, truth


def dice(pred: np.ndarray, truth: np.ndarray) -> float:
    """Convention écrite : 1 si les deux masques sont vides."""
    pred, truth = _prepare(pred, truth)
    total = pred.sum() + truth.sum()
    if total == 0:
        return 1.0
    return float(2 * (pred & truth).sum() / total)


def iou(pred: np.ndarray, truth: np.ndarray) -> float:
    """Même convention que le Dice."""
    pred, truth = _prepare(pred, truth)
    union = (pred | truth).sum()
    if union == 0:
        return 1.0
    return float((pred & truth).sum() / union)


def pixel_scores(pred: np.ndarray, truth: np.ndarray) -> dict[str, float]:
    """Sensibilité, spécificité et précision par pixel (NaN si non défini)."""
    pred, truth = _prepare(pred, truth)
    common = (pred & truth).sum()
    background = ~truth
    return {
        # part de la tumeur retrouvée
        "sensitivity": float(common / truth.sum()) if truth.any() else float("nan"),
        # part du fond correctement laissée à 0
        "specificity": float((~pred & background).sum() / background.sum()) if background.any() else float("nan"),
        # part du coloriage qui est juste
        "precision": float(common / pred.sum()) if pred.any() else float("nan"),
    }


def lesion_sensitivity(pred: np.ndarray, truth: np.ndarray) -> float:
    """Part des tumeurs détectées : le garde-fou du projet.

    Règle choisie : une lésion est détectée dès qu'un pixel prédit la touche.
    NaN si la coupe ne contient aucune tumeur.
    """
    pred, truth = _prepare(pred, truth)
    labels, count = ndi.label(truth)
    if count == 0:
        return float("nan")
    found = sum((pred & (labels == i)).any() for i in range(1, count + 1))
    return float(found / count)


def _border(mask: np.ndarray) -> np.ndarray:
    """Pixels du bord : le masque moins le masque rétréci."""
    return mask & ~ndi.binary_erosion(mask)


def hd95(pred: np.ndarray, truth: np.ndarray, spacing_mm: float) -> float:
    """NaN si un masque est vide : ces cas sont exclus du HD95 et COMPTÉS dans le tableau."""
    pred, truth = _prepare(pred, truth)
    if not pred.any() or not truth.any():
        return float("nan")
    border_pred, border_truth = _border(pred), _border(truth)
    to_truth = ndi.distance_transform_edt(~border_truth, sampling=spacing_mm)[border_pred]
    to_pred = ndi.distance_transform_edt(~border_pred, sampling=spacing_mm)[border_truth]
    return float(np.percentile(np.concatenate([to_truth, to_pred]), 95))


def false_islands(pred: np.ndarray, truth: np.ndarray) -> int:
    """Nombre de composantes prédites qui ne touchent aucune tumeur réelle."""
    pred, truth = _prepare(pred, truth)
    labels, count = ndi.label(pred)
    return int(sum(not (truth & (labels == i)).any() for i in range(1, count + 1)))