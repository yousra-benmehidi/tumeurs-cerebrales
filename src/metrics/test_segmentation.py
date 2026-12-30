"""Tests des métriques : résultats calculés à la main sur de petits masques."""

import numpy as np
import pytest

from src.metrics.segmentation import dice, false_islands, hd95, iou, lesion_sensitivity, pixel_scores

EMPTY = np.zeros((20, 20), dtype=bool)


def rect(r1, r2, c1, c2):
    mask = EMPTY.copy()
    mask[r1:r2, c1:c2] = True
    return mask


def test_exemple_a_la_main():
    truth, pred = rect(1, 3, 1, 3), rect(1, 3, 1, 4)  # 4 vrais, 6 prédits, 4 communs
    assert dice(pred, truth) == pytest.approx(0.8)
    assert iou(pred, truth) == pytest.approx(4 / 6)
    scores = pixel_scores(pred, truth)
    assert scores["sensitivity"] == 1
    assert scores["precision"] == pytest.approx(4 / 6)
    assert scores["specificity"] == pytest.approx(394 / 396)


def test_masques_identiques():
    mask = rect(5, 10, 5, 10)
    assert dice(mask, mask) == iou(mask, mask) == 1
    assert hd95(mask, mask, 1.0) == 0


def test_masques_vides():
    assert dice(EMPTY, EMPTY) == iou(EMPTY, EMPTY) == 1
    assert np.isnan(hd95(EMPTY, EMPTY, 1.0))
    assert np.isnan(lesion_sensitivity(EMPTY, EMPTY))


def test_tumeur_inventee():
    assert dice(rect(0, 2, 0, 2), EMPTY) == 0


def test_petite_tumeur_ratee():
    big = rect(2, 12, 2, 12)  # 100 pixels
    truth = big | rect(15, 16, 14, 19)  # + une petite de 5 pixels
    assert dice(big, truth) == pytest.approx(200 / 205)
    assert lesion_sensitivity(big, truth) == 0.5


def test_faux_ilots():
    truth = rect(2, 6, 2, 6)
    pred = truth | rect(10, 11, 10, 11) | rect(15, 17, 15, 17)
    assert false_islands(pred, truth) == 2


def test_hd95_en_mm():
    truth, pred = rect(5, 6, 5, 6), rect(5, 6, 8, 9)  # 3 pixels d'écart
    assert hd95(pred, truth, 1.0) == 3
    assert hd95(pred, truth, 0.5) == 1.5


def test_masque_0_255():
    truth = rect(1, 3, 1, 3)
    assert dice(truth.astype(np.uint8) * 255, truth) == 1


def test_tailles_differentes():
    with pytest.raises(ValueError):
        dice(np.zeros((5, 5)), EMPTY)