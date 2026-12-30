"""Tests de l'enchaînement par fichier YAML. Lancer : python -m pytest"""

from pathlib import Path

import numpy as np
import pytest

from src.postprocess.pipeline import apply_pipeline, load_pipeline

CONFIGS = Path(__file__).resolve().parents[2] / "configs"


def example():
    """Un carré avec un trou, et un pixel isolé."""
    mask = np.zeros((30, 30), dtype=bool)
    mask[5:15, 5:15] = True
    mask[9:11, 9:11] = False
    mask[25, 25] = True
    return mask


def test_baseline_renvoie_le_masque_brut():
    steps = load_pipeline(CONFIGS / "baseline.yaml")
    assert steps == []
    assert np.array_equal(apply_pipeline(example(), steps), example())


def test_fermeture_puis_surface():
    steps = load_pipeline(CONFIGS / "fermeture_surface.yaml")
    assert steps == [("closing_fill", {"radius": 1}), ("area_filter", {"min_area": 20})]
    result = apply_pipeline(example(), steps)
    assert result[9, 9]  # trou bouché
    assert not result[25, 25]  # pixel isolé supprimé


def test_operation_sans_parametre(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("steps:\n  - largest_component\n", encoding="utf-8")
    assert load_pipeline(path) == [("largest_component", {})]


def test_operation_inconnue(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("steps:\n  - ouverture: {radius: 1}\n", encoding="utf-8")
    with pytest.raises(ValueError):
        load_pipeline(path)