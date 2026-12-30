"""Étape 5 : une fonction par opération (section 4).

Contrat commun : reçoit un masque booléen (H, W), renvoie un NOUVEAU masque booléen
de même taille, sans modifier l'entrée.
"""

import numpy as np
from scipy import ndimage as ndi


def _disk(radius: int) -> np.ndarray:
    """Petit disque de True : la forme utilisée pour rétrécir et gonfler."""
    y, x = np.ogrid[-radius : radius + 1, -radius : radius + 1]
    return x**2 + y**2 <= radius**2


def median_filter(mask: np.ndarray, size: int = 3) -> np.ndarray:
    """Pixels isolés. À explorer : size 3, 5, 7. Risque : érode les petites structures."""
    return ndi.median_filter(mask.astype(np.uint8), size=size).astype(bool)


def opening(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Faux îlots. À explorer : disque de rayon 1 à 5. Risque : supprime de petites tumeurs."""
    return ndi.binary_opening(mask, structure=_disk(radius))


def closing_fill(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Trous internes. À explorer : rayon 1 à 5. Risque : fusionne deux lésions proches."""
    # Marge de zéros : sans elle, une tumeur au bord de l'image serait rognée.
    padded = np.pad(mask, radius)
    closed = ndi.binary_closing(padded, structure=_disk(radius))
    height, width = mask.shape
    closed = closed[radius : radius + height, radius : radius + width]
    return ndi.binary_fill_holes(closed)


def gaussian_smooth(mask: np.ndarray, sigma: float = 1.0, threshold: float = 0.5) -> np.ndarray:
    """Contours en dents de scie. À explorer : sigma 0,5 à 3. Risque : déplace le bord."""
    return ndi.gaussian_filter(mask.astype(float), sigma=sigma) >= threshold


def area_filter(mask: np.ndarray, min_area: int = 10) -> np.ndarray:
    """Petits faux positifs. À explorer : 10 à 500 pixels. Risque : perd de vraies tumeurs."""
    labels, _ = ndi.label(mask)  # numérote les taches : 1, 2, 3... (0 = fond)
    areas = np.bincount(labels.ravel())  # surface de chaque tache
    keep = areas >= min_area
    keep[0] = False  # le fond n'est jamais une tumeur
    return keep[labels]


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Îlots multiples. Risque : perd les lésions multifocales."""
    labels, count = ndi.label(mask)
    if count == 0:
        return np.zeros(mask.shape, dtype=bool)
    areas = np.bincount(labels.ravel())
    areas[0] = 0  # on ignore le fond
    return labels == areas.argmax()


# Au-delà du minimum de six, selon le niveau choisi :
# contours actifs, cohérence 3D entre coupes, CRF dense.