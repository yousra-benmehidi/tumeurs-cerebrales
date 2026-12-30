"""Tests sur masques synthétiques (section 5, étape 5). Lancer : python -m pytest"""

import numpy as np
import pytest

from src.postprocess.operations import (
    area_filter,
    closing_fill,
    gaussian_smooth,
    largest_component,
    median_filter,
    opening,
)

ALL = [median_filter, opening, closing_fill, gaussian_smooth, area_filter, largest_component]
NOISE = [(3, 3), (5, 50), (30, 58), (55, 6), (58, 40)]  # pixels isolés, loin du disque


def disk(row, col, radius, size=64):
    y, x = np.ogrid[:size, :size]
    return (y - row) ** 2 + (x - col) ** 2 <= radius**2


def noisy_disk():
    mask = disk(32, 28, 12)
    for pixel in NOISE:
        mask[pixel] = True
    return mask


@pytest.mark.parametrize("operation", [median_filter, opening, gaussian_smooth, area_filter, largest_component])
def test_disque_bruite(operation):
    """Un disque avec des pixels isolés : le bruit disparaît, le disque reste."""
    clean, result = disk(32, 28, 12), operation(noisy_disk())
    assert not any(result[pixel] for pixel in NOISE)
    assert 2 * (result & clean).sum() / (result.sum() + clean.sum()) > 0.97  # Dice


def test_masque_avec_trou():
    """closing_fill remplit le trou."""
    full = disk(32, 28, 12)
    holed = full & ~disk(32, 28, 4)
    result = closing_fill(holed)
    assert result[32, 28]
    assert (result & full).sum() == full.sum()


def test_fermeture_au_bord():
    """Une tumeur qui touche le bord de l'image n'est pas rognée."""
    mask = disk(0, 30, 10)
    assert closing_fill(mask, radius=3)[mask].all()


@pytest.mark.parametrize("operation", ALL)
def test_masque_vide(operation):
    """Chaque opération accepte un masque vide et renvoie un masque vide."""
    assert not operation(np.zeros((64, 64), dtype=bool)).any()


@pytest.mark.parametrize("operation", ALL)
def test_contrat(operation):
    """Même taille, booléen, et le masque d'entrée n'est pas modifié."""
    mask = noisy_disk()
    before = mask.copy()
    result = operation(mask)
    assert result.shape == mask.shape and result.dtype == bool
    assert np.array_equal(mask, before)


def test_seuil_de_surface():
    """Le danger du projet : un seuil trop haut efface une vraie petite tumeur."""
    small = disk(10, 10, 3)
    mask = disk(40, 40, 12) | small
    area = int(small.sum())
    assert area_filter(mask, min_area=area)[10, 10]
    assert not area_filter(mask, min_area=area + 1)[10, 10]


def test_plus_grande_perd_la_deuxieme_tumeur():
    mask = disk(40, 40, 12) | disk(10, 10, 5)
    result = largest_component(mask)
    assert result[40, 40] and not result[10, 10]