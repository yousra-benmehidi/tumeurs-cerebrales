"""Étape 2 : découpage PAR PATIENT, jamais par coupe (70 / 15 / 15).

Sortie prévue : DATA_DIR / "splits.csv", avec les colonnes patient et split.
"""
import random

def split_patients(patients: list[str], seed: int) -> dict[str, str]:
    """Associe chaque patient à « train », « val » ou « test ».

    Règle : même graine = même découpage, quel que soit l'ordre de la liste reçue.
    """
    names = sorted(set(patients))
    rng=random.Random(seed)
    rng.shuffle(names)
    # Diviser les patients en trois groupes
    n_train = int(0.7 * len(names))
    n_val = int(0.15 * len(names))
    train_names = names[:n_train]
    val_names = names[n_train:n_train + n_val]
    test_names = names[n_train + n_val:]
    # Associer chaque patient à un groupe
    split_dict = {name: "train" for name in train_names}
    split_dict.update({name: "val" for name in val_names})
    split_dict.update({name: "test" for name in test_names})
    return split_dict


def main() -> None:
    raise NotImplementedError("TODO")


if __name__ == "__main__":
    main()
