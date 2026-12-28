"""Réglages communs à tout le projet."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# TUMEURS_DATA_DIR permet de garder les images hors de OneDrive.
DATA_DIR = Path(os.environ.get("TUMEURS_DATA_DIR", ROOT / "data")).resolve()
RESULTS_DIR = ROOT / "results"
SEED = 42
