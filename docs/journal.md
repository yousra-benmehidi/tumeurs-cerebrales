# Journal

Une entrée par séance : ce qui a été fait, ce qui a été décidé et pourquoi, la suite.

## 2026-12-27

**Fait.** Mise en place du dépôt : scripts de données, modèles, post-traitement, métriques, démonstration.

**Décidé.**

* Jeu de données : Kaggle LGG, comme prévu dans le ticket, à la place du jeu de Jun Cheng (figshare) utilisé dans
la première version. Ses coupes sans tumeur permettent de mesurer les fausses alertes.
* HD95 en pixels : la taille des pixels n'est pas fournie.
* Une seule classe « tumeur » : la question porte sur les contours, pas sur le type de tumeur.
* Prédictions brutes enregistrées avec un seuil de score bas (0,05), pour que le tri relève du post-traitement.
* Bootstrap sur les patients et non sur les coupes, car les coupes d'un patient se ressemblent.

**Suite.** Télécharger les données complètes, entraîner YOLO et Mask R-CNN, demander l'accès à SAM 3.

## 2026-12-28

**Fait.** Dépôt remis à l'état de squelette, selon la structure de la section 11 du cahier des charges.

**Décidé.**

* HD95 : les masques vides sont exclus et comptés (section 6). Cela remplace la convention de la diagonale.
* Les tests sont placés à côté du code, car la structure demandée n'a pas de dossier de tests.
* Normalisation : z-score par volume et par canal, limité à \[-5, 5], puis passage en 0-255.
À ±3, environ 8 % des pixels de tumeur sur la FLAIR étaient coupés.
* Conversion 3D vers 2D : les coupes Kaggle sont déjà en 2D ; elles sont regroupées par patient pour le z-score.

**À trancher.** Niveau du projet, membre B, taille de pixel à utiliser pour le HD95 en mm.



## 2026-12-30



**Fait.**

\- Métriques codées et testées : Dice, IoU, scores par pixel, sensibilité par lésion, HD95, faux îlots.

\- Six opérations de post-traitement codées et testées, enchaînées par un fichier YAML.

\- Contrôle des données : 3929 coupes, dont 1373 avec tumeur, 0 problème de fichier.

\- Contrôle visuel de 20 coupes de 20 patients : 16 correctes, 4 douteuses (n° 8, 15, 17, 19), 0 décalée.



**Décidé.**





\- Données gardées telles quelles : les coupes douteuses sont peu visibles, pas décalées.

**À trancher** Une lésion est comptée comme détectée dès qu'un pixel prédit la touche : à valider à deux.

Niveau du projet et taille de pixel pour le HD95 en mm.

