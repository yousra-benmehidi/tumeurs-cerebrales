# Post-traitement de segmentations de tumeurs cérébrales en IRM

**Problématique.** Combien un post-traitement bien conçu améliore-t-il la segmentation des tumeurs,
sans faire perdre de petites tumeurs réelles ?

> Aide à la décision, jamais un outil de diagnostic.

**Niveau** : *à choisir (allégé, standard ou avancé)*

| Rôle | Membre |
|---|---|
| A, modèles et données | Yousra Benmehidi |
| B, post-traitement et évaluation | *à compléter* |

## Installation

```powershell
python -m venv C:\venvs\tumeurs
C:\venvs\tumeurs\Scripts\Activate.ps1
pip install -r requirements.txt
```

Si le dépôt est dans OneDrive, garder les images ailleurs :

```powershell
$env:TUMEURS_DATA_DIR = "C:\donnees\tumeurs"
```

## Données

[Brain MRI Segmentation (Kaggle, LGG)](https://www.kaggle.com/datasets/mateuszbuda/lgg-mri-segmentation) :
environ 110 patients, coupes 2D de 256 × 256 pixels avec masques.

```powershell
python scripts/download.py
```

Les images ne sont jamais versionnées.

## Règles du projet

- Découpage par patient, jamais par coupe, vérifié par un test automatique.
- Intensités normalisées par volume (z-score).
- Coupes sans tumeur gardées à part, pour mesurer les faux positifs.
- Masques bruts et probabilités enregistrés en `.npy`, pour ne jamais ré-inférer.
- Paramètres réglés sur la validation uniquement ; test utilisé une seule fois.
- Dice = 1 si les deux masques sont vides ; HD95 non calculé sur un masque vide, cas comptés dans le tableau.
- Graine aléatoire fixée dans `src/__init__.py`.

## Avancement

- [ ] Découpage par patient et test anti-fuite
- [ ] Normalisation et conversions (YOLO, COCO)
- [ ] Contrôle visuel de 20 coupes
- [ ] Masques bruts : YOLO-seg, puis second modèle
- [ ] Métriques de référence, par coupe et par patient
- [ ] Module de post-traitement testé
- [ ] Ablation, petites tumeurs, combinaisons
- [ ] Galerie, démonstration, rapport, présentation

## Reproduire les tableaux

*À compléter : une commande par tableau.*

## Organisation

```
configs/          pipelines de post-traitement (YAML)
data/             vide, rempli par scripts/download.py
scripts/          téléchargement, découpage, conversion
src/models/       YOLO, Mask R-CNN, SAM 3
src/postprocess/  une fonction par opération
src/metrics/      Dice, IoU, HD95, bootstrap
notebooks/        exploration et figures
results/          tableaux CSV et figures
app/              démonstration
docs/             rapport, présentation, journal
```

Les tests (`test_*.py`) sont à côté du code qu'ils vérifient. Pour les lancer : `python -m pytest`.
