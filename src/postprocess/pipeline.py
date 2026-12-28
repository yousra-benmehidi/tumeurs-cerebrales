"""Étape 5 : enchaîne les opérations décrites dans un fichier de configs/."""

from pathlib import Path

import numpy as np


def load_pipeline(path: Path) -> list[tuple[str, dict]]:
    """Lit le YAML et renvoie [(nom de l'opération, paramètres), ...] dans l'ordre."""
    raise NotImplementedError("TODO")


def apply_pipeline(mask: np.ndarray, steps: list[tuple[str, dict]]) -> np.ndarray:
    """Applique les opérations dans l'ordre. Une liste vide renvoie le masque brut."""
    raise NotImplementedError("TODO")
