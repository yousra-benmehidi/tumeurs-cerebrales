"""Étape 5 : enchaîne les opérations décrites dans un fichier de configs/."""

from pathlib import Path

import numpy as np
import yaml

from src.postprocess import operations

# Les seuls noms autorisés dans les fichiers YAML.
OPERATIONS = {
    "median_filter": operations.median_filter,
    "opening": operations.opening,
    "closing_fill": operations.closing_fill,
    "gaussian_smooth": operations.gaussian_smooth,
    "area_filter": operations.area_filter,
    "largest_component": operations.largest_component,
}


def load_pipeline(path: Path) -> list[tuple[str, dict]]:
    """Lit le YAML et renvoie [(nom de l'opération, paramètres), ...] dans l'ordre."""
    config = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    steps = []
    for step in config["steps"] or []:
        if isinstance(step, str):  # opération sans paramètre : "- largest_component"
            step = {step: None}
        for name, params in step.items():
            if name not in OPERATIONS:
                raise ValueError(f"Opération inconnue : {name}. Choix : {sorted(OPERATIONS)}")
            steps.append((name, params or {}))
    return steps


def apply_pipeline(mask: np.ndarray, steps: list[tuple[str, dict]]) -> np.ndarray:
    """Applique les opérations dans l'ordre. Une liste vide renvoie le masque brut."""
    result = np.array(mask, dtype=bool)  # copie : le masque brut n'est pas modifié
    for name, params in steps:
        result = OPERATIONS[name](result, **params)
    return result