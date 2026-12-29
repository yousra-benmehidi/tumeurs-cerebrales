"""Étape 2 : découpage PAR PATIENT, jamais par coupe (70 / 15 / 15).

Sortie prévue : DATA_DIR / "splits.csv", avec les colonnes patient et split.
"""
import csv
import random
import zipfile
from src import DATA_DIR, SEED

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
    with zipfile.ZipFile(DATA_DIR / "raw" / "lgg-mri-segmentation.zip") as archive:
        paths = archive.namelist()

    # Un masque par coupe : on récupère l'identifiant du patient dans chaque nom de fichier.
    ids = []
    for path in paths:
        # L'archive contient tout en double : on ne garde que le dossier kaggle_3m/.
        if path.startswith("kaggle_3m/") and path.endswith("_mask.tif"):
            filename = path.split("/")[-1]
            patient = "_".join(filename.split("_")[:3])  # ex. TCGA_CS_4941
            ids.append(patient)
    print(len(ids), "coupes,", len(set(ids)), "patients")

    # Découper les patients, puis enregistrer le résultat.
    split_dict = split_patients(ids, SEED)
    with open(DATA_DIR / "splits.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["patient", "split"])
        for patient in sorted(split_dict):
            writer.writerow([patient, split_dict[patient]])

    for name in ["train", "val", "test"]:
        print(name, ":", list(split_dict.values()).count(name), "patients")


if __name__ == "__main__":
    main()
