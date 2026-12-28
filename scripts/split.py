"""Étape 2 : découpage PAR PATIENT, jamais par coupe (70 / 15 / 15).

Sortie prévue : DATA_DIR / "splits.csv", avec les colonnes patient et split.
"""


def split_patients(patients: list[str], seed: int) -> dict[str, str]:
    """Associe chaque patient à « train », « val » ou « test ».

    Règle : même graine = même découpage, quel que soit l'ordre de la liste reçue.
    """
    raise NotImplementedError("TODO")


def main() -> None:
    raise NotImplementedError("TODO")


if __name__ == "__main__":
    main()
