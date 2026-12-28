"""Étape 5 : une fonction par opération (section 4).

Contrat commun : reçoit un masque booléen (H, W), renvoie un NOUVEAU masque booléen
de même taille, sans modifier l'entrée.
"""

import numpy as np


def median_filter(mask: np.ndarray, size: int = 3) -> np.ndarray:
    """Pixels isolés. À explorer : size 3, 5, 7. Risque : érode les petites structures."""
    raise NotImplementedError("TODO")


def opening(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Faux îlots. À explorer : disque de rayon 1 à 5. Risque : supprime de petites tumeurs."""
    raise NotImplementedError("TODO")


def closing_fill(mask: np.ndarray, radius: int = 1) -> np.ndarray:
    """Trous internes. À explorer : rayon 1 à 5. Risque : fusionne deux lésions proches."""
    raise NotImplementedError("TODO")


def gaussian_smooth(mask: np.ndarray, sigma: float = 1.0, threshold: float = 0.5) -> np.ndarray:
    """Contours en dents de scie. À explorer : sigma 0,5 à 3. Risque : déplace le bord."""
    raise NotImplementedError("TODO")


def area_filter(mask: np.ndarray, min_area: int = 10) -> np.ndarray:
    """Petits faux positifs. À explorer : 10 à 500 pixels. Risque : perd de vraies tumeurs."""
    raise NotImplementedError("TODO")


def largest_component(mask: np.ndarray) -> np.ndarray:
    """Îlots multiples. Risque : perd les lésions multifocales."""
    raise NotImplementedError("TODO")


# Au-delà du minimum de six, selon le niveau choisi :
# contours actifs, cohérence 3D entre coupes, CRF dense.
