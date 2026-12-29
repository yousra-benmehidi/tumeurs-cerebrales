"""Étape 3 : Mask R-CNN (torchvision, maskrcnn_resnet50_fpn_v2).

Entraîner, puis enregistrer les masques bruts :
    python -m src.models.mask_rcnn train
    python -m src.models.mask_rcnn masks --split val

Sorties dans results/predictions/mask_rcnn/<split>/, au même format que YOLO :
    <coupe>_proba.npy : probabilité de tumeur par pixel, entre 0 et 1
    <coupe>_mask.npy  : masque brut (True = tumeur), c'est-à-dire proba > 0,5
"""

import argparse
import csv
import json
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision.models.detection import MaskRCNN_ResNet50_FPN_V2_Weights, maskrcnn_resnet50_fpn_v2
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
from torchvision.models.detection.mask_rcnn import MaskRCNNPredictor

from src import DATA_DIR, RESULTS_DIR, SEED

IMAGE_SIZE = 512  # même taille que pour YOLO
MIN_SCORE = 0.25  # score minimal d'une détection, même valeur que pour YOLO
BATCH_SIZE = 8
LEARNING_RATE = 1e-4
RUN_DIR = RESULTS_DIR / "runs" / "mask_rcnn"
BEST_WEIGHTS = RUN_DIR / "best.pt"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class CocoSlices(Dataset):
    """Lit un fichier COCO : donne l'image et ses tumeurs (boîtes, classes, masques)."""

    def __init__(self, coco_json: Path, flip: bool = False):
        coco = json.loads(coco_json.read_text(encoding="utf-8"))
        self.image_dir = DATA_DIR / "images" / coco_json.stem  # train.json -> images/train
        self.images = coco["images"]
        self.flip = flip
        self.annotations = {image["id"]: [] for image in self.images}
        for annotation in coco["annotations"]:
            self.annotations[annotation["image_id"]].append(annotation)

    def __len__(self) -> int:
        return len(self.images)

    def __getitem__(self, index: int):
        info = self.images[index]
        image = read_image(self.image_dir / info["file_name"])
        boxes, masks = [], []
        for annotation in self.annotations[info["id"]]:
            x, y, width, height = annotation["bbox"]
            boxes.append([x, y, x + width, y + height])  # torchvision attend les deux coins
            points = np.array(annotation["segmentation"][0], np.int32).reshape(-1, 2)
            masks.append(cv2.fillPoly(np.zeros((info["height"], info["width"]), np.uint8), [points], 1))

        # Les reshape gardent la bonne forme même sans tumeur (0 boîte, 0 masque).
        boxes = torch.tensor(boxes, dtype=torch.float32).reshape(-1, 4)
        masks = torch.from_numpy(np.array(masks, np.uint8).reshape(-1, info["height"], info["width"]))
        if self.flip and torch.rand(1) < 0.5:  # miroir gauche-droite
            image, masks = image.flip(-1), masks.flip(-1)
            boxes[:, [0, 2]] = info["width"] - boxes[:, [2, 0]]
        return image, {"boxes": boxes, "labels": torch.ones(len(boxes), dtype=torch.int64), "masks": masks}


def read_image(path: Path) -> torch.Tensor:
    """Image (3, H, W) entre 0 et 1. La normalisation finale est faite dans le modèle."""
    image = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return torch.from_numpy(image).permute(2, 0, 1).float() / 255


def collate(batch):
    """Garde des listes : le nombre de tumeurs change d'une image à l'autre."""
    images, targets = zip(*batch)
    return list(images), list(targets)


def build_model(pretrained: bool) -> torch.nn.Module:
    """Mask R-CNN dont les deux sorties sont remplacées pour 2 classes : fond et tumeur."""
    model = maskrcnn_resnet50_fpn_v2(
        weights=MaskRCNN_ResNet50_FPN_V2_Weights.DEFAULT if pretrained else None,
        weights_backbone=None,
        min_size=IMAGE_SIZE,
        max_size=IMAGE_SIZE,
        box_score_thresh=MIN_SCORE,
    )
    heads = model.roi_heads
    heads.box_predictor = FastRCNNPredictor(heads.box_predictor.cls_score.in_features, 2)
    heads.mask_predictor = MaskRCNNPredictor(heads.mask_predictor.conv5_mask.in_channels, 256, 2)
    return model.to(DEVICE)


@torch.no_grad()
def predict_proba(model: torch.nn.Module, image: torch.Tensor) -> np.ndarray:
    """Probabilité de tumeur par pixel (H, W) ; 0 en dehors des boîtes détectées."""
    masks = model([image.to(DEVICE)])[0]["masks"]  # (détections, 1, H, W)
    if len(masks) == 0:
        return np.zeros(image.shape[1:], np.float16)
    # Plusieurs détections : on garde la plus forte.
    return masks[:, 0].amax(dim=0).cpu().numpy().astype(np.float16)


def validate(model: torch.nn.Module, dataset: CocoSlices) -> tuple[float, float, int]:
    """Dice moyen (toutes les coupes), Dice moyen (coupes avec tumeur), nombre de faux positifs."""
    model.eval()
    with_tumor, without_tumor = [], []
    for image, target in dataset:
        predicted = predict_proba(model, image) > 0.5
        truth = target["masks"].numpy().any(axis=0)
        total = predicted.sum() + truth.sum()
        # Section 6 : Dice = 1 si les deux masques sont vides.
        dice = 2 * (predicted & truth).sum() / total if total else 1.0
        (with_tumor if truth.any() else without_tumor).append(dice)
    false_positives = sum(dice == 0 for dice in without_tumor)
    return float(np.mean(with_tumor + without_tumor)), float(np.mean(with_tumor)), false_positives


def train(coco_json: Path, epochs: int, seed: int) -> Path:
    """Ajustement fin depuis les poids COCO. Renvoie le chemin des meilleurs poids."""
    torch.manual_seed(seed)
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(
        CocoSlices(coco_json, flip=True), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, collate_fn=collate
    )
    validation = CocoSlices(coco_json.with_name("val.json"))

    model = build_model(pretrained=True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, epochs)  # le pas diminue peu à peu
    use_amp = DEVICE.type == "cuda"  # calculs en 16 bits : plus rapide sur GPU
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_dice = -1.0
    with open(RUN_DIR / "results.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["epoch", "loss", "val_dice", "val_dice_tumeur", "val_faux_positifs", "minutes"])
        for epoch in range(1, epochs + 1):
            start = time.time()
            model.train()
            losses = []
            for step, (images, targets) in enumerate(loader, start=1):
                images = [image.to(DEVICE) for image in images]
                targets = [{key: value.to(DEVICE) for key, value in target.items()} for target in targets]
                with torch.autocast(DEVICE.type, enabled=use_amp):
                    loss = sum(model(images, targets).values())  # boîtes + classes + masques
                if not torch.isfinite(loss):
                    raise RuntimeError(f"Perte non finie à l'époque {epoch}, lot {step}")
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                losses.append(loss.item())
                if step % 50 == 0:
                    print(f"  époque {epoch}, lot {step}/{len(loader)}, perte {np.mean(losses):.3f}", flush=True)
            scheduler.step()

            dice, dice_tumor, false_positives = validate(model, validation)
            minutes = (time.time() - start) / 60
            print(
                f"Époque {epoch}/{epochs} : perte {np.mean(losses):.3f}, Dice val {dice:.3f}, "
                f"avec tumeur {dice_tumor:.3f}, faux positifs {false_positives}, {minutes:.1f} min",
                flush=True,
            )
            writer.writerow([epoch, np.mean(losses), dice, dice_tumor, false_positives, minutes])
            file.flush()
            # Seule la validation choisit les poids, jamais le test.
            if dice > best_dice:
                best_dice = dice
                torch.save(model.state_dict(), BEST_WEIGHTS)
    return BEST_WEIGHTS


def save_raw_masks(weights: Path, split: str, out_dir: Path) -> None:
    """Enregistre masques bruts ET probabilités (.npy) pour ne jamais ré-inférer."""
    out_dir.mkdir(parents=True, exist_ok=True)
    model = build_model(pretrained=False)
    model.load_state_dict(torch.load(weights, map_location=DEVICE, weights_only=True))
    model.eval()
    total = detected = 0
    for path in sorted((DATA_DIR / "images" / split).glob("*.png")):
        proba = predict_proba(model, read_image(path))
        mask = proba > 0.5
        np.save(out_dir / f"{path.stem}_proba.npy", proba)
        np.save(out_dir / f"{path.stem}_mask.npy", mask)
        total += 1
        detected += bool(mask.any())
    print(f"{split} : {total} coupes enregistrées, dont {detected} avec une tumeur prédite -> {out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["train", "masks"])
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--split", choices=["val", "test"], default="val")
    args = parser.parse_args()

    if args.action == "train":
        print("Meilleurs poids :", train(DATA_DIR / "coco" / "train.json", args.epochs, SEED))
    else:
        save_raw_masks(BEST_WEIGHTS, args.split, RESULTS_DIR / "predictions" / "mask_rcnn" / args.split)


if __name__ == "__main__":
    main()
