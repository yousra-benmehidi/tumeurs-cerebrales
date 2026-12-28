"""Étape 6 : intervalles de confiance."""

import numpy as np


def bootstrap_ci(
    values: np.ndarray, patients: np.ndarray, n_resamples: int, seed: int
) -> tuple[float, float, float]:
    """Moyenne et IC à 95 %, en tirant des PATIENTS : les coupes d'un patient se ressemblent."""
    raise NotImplementedError("TODO")
