"""Test automatique contre la fuite de données (section 6). Lancer : python -m pytest"""

import csv
from scripts.split import split_patients
from src import DATA_DIR


def test_aucun_patient_dans_deux_ensembles():
    """Vérifie que chaque patient est affecté à un seul ensemble (train, val ou test)."""
    with open(DATA_DIR / "splits.csv", newline="", encoding="utf-8") as file:
        reader = csv.DictReader(file)
        patients = [row["patient"] for row in reader]
    assert len(patients) == len(set(patients)), "Un patient est présent dans plusieurs ensembles."


def test_tous_les_patients_sont_affectes():
    """Vérifie que les patients reçus et les patients affectés sont les mêmes."""
    patients = [f"patient{i}" for i in range(20)]
    split = split_patients(patients, 42)
    assert set(split) == set(patients), "Des patients manquent ou sont en trop."


def test_meme_graine_meme_decoupage():
    """Même graine = même découpage, même si la liste arrive dans un autre ordre."""
    patients = [f"patient{i}" for i in range(20)]
    seed = 42
    split1 = split_patients(patients, seed)
    split2 = split_patients(patients[::-1], seed)
    assert split1 == split2, "Le découpage n'est pas identique pour la même graine."
