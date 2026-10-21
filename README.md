# 🚗 Classification de voitures par marque — PyTorch (CNN maison vs ResNet18)

![Python](https://img.shields.io/badge/Python-3.13-3776ab)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-ee4c2c)
![torchvision](https://img.shields.io/badge/torchvision-ResNet18-ee4c2c)

Pipeline complet de **vision par ordinateur** qui classe des photos de voitures en 4 marques :
**BMW, Mercedes, Tesla, Toyota**.

Le but n'était pas d'atteindre un score record, mais de construire et de comprendre **chaque étape**
d'un projet de deep learning : collecte des images sur le web, découpage train/test, augmentation,
chargement PyTorch, entraînement de deux modèles (un CNN écrit à la main et un ResNet18 pré-entraîné),
évaluation et visualisation des prédictions.

## Architecture du pipeline

```mermaid
flowchart LR
    A[Bing Images<br/>icrawler] -->|get_data.py| B[data/BMW · Mercedes · Tesla · Toyota]
    B -->|split 80/20| C[data/train · data/test]
    C -->|dataset.py<br/>ImageFolder + transforms| D[DataLoader<br/>batch 32]
    D -->|train.py| E1[BaseModel<br/>CNN type TinyVGG · SGD]
    D -->|train.py| E2[ResNet18 ImageNet<br/>transfer learning · Adam]
    E1 --> F[outputs/models/base_model.pth]
    F -->|prediction.py| G[8 images test au hasard<br/>vraie classe vs prédiction]
```

## Structure du projet

```
mini_car_classification/
├── get_data.py          # collecte (icrawler), split train/test, exploration visuelle du dataset
├── src/
│   ├── dataset.py       # transforms + ImageFolder + DataLoader
│   ├── model.py         # BaseModel (CNN maison) et get_resnet18 (transfer learning)
│   ├── utils.py         # train_step, test_step, eval_model, accuracy_fn, make_prediction
│   ├── train.py         # entraîne les deux modèles, compare, sauvegarde le checkpoint
│   └── prediction.py    # charge le checkpoint et affiche les prédictions sur des images test
├── data/                # images (train/ et test/, un dossier par marque)
├── outputs/models/      # poids sauvegardés
└── requirements.txt
```

## Les données

- **Collecte automatique** avec `icrawler` (`BingImageCrawler`), une requête par marque (« BMW car », …).
- **Split** aléatoire 80 % train / 20 % test, un sous-dossier par classe pour être lu par `ImageFolder`.
- Environ 100 images par classe : un dataset volontairement **petit et bruité** (images web non nettoyées).

**Prétraitement** (`src/dataset.py`)

| Étape | Train | Test |
|---|---|---|
| Redimensionnement | 224 × 224 | 224 × 224 |
| Augmentation | flip horizontal aléatoire, rotation ±20° | — |
| Normalisation | moyenne/écart-type ImageNet | moyenne/écart-type ImageNet |

## Les modèles (`src/model.py`)

### 1. BaseModel — CNN écrit à la main (inspiré de TinyVGG)

```
Entrée 3×224×224
 └─ Bloc 1 : Conv3×3(32) → ReLU → Conv3×3(32) → ReLU → MaxPool 2×2   → 32×112×112
 └─ Bloc 2 : Conv3×3(32) → ReLU → Conv3×3(32) → ReLU → MaxPool 2×2   → 32×56×56
 └─ Classifieur : Flatten → Linear(32·56·56 → 4)
```

Entraîné de zéro avec `CrossEntropyLoss` et SGD (lr = 1e-4), 10 époques.

### 2. ResNet18 — transfert d'apprentissage

- Poids pré-entraînés ImageNet (`ResNet18_Weights.DEFAULT`).
- Tout le réseau est **gelé**, seule la dernière couche `fc` est remplacée par une couche à 4 sorties
  et entraînée (extraction de caractéristiques).
- `CrossEntropyLoss` + Adam (lr = 3e-4), 10 époques.

`train.py` affiche la perte et l'accuracy à chaque époque pour les deux modèles, puis les compare avec
`eval_model` sur le jeu de test.

## Lancer le projet

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# depuis la racine du dépôt
python src/train.py        # entraîne BaseModel et ResNet18, sauvegarde outputs/models/base_model.pth
python src/prediction.py   # affiche 8 images test avec la vraie classe et la prédiction (vert = juste)
```

Pour reconstruire le dataset : décommenter `download_image(classes)` puis `split_data(data_path)` dans
`get_data.py`.

## Résultats

Résultats observés avec le BaseModel sur le petit dataset (~128 images d'entraînement) :

| Métrique | Valeur |
|---|---|
| Accuracy train | ~25–40 % |
| Accuracy test | ~0–55 % selon l'époque |

Avec 4 classes, le hasard donne 25 % : le CNN entraîné de zéro n'apprend presque rien avec si peu
d'images, ce qui est exactement ce que le projet voulait mettre en évidence. Le ResNet18 pré-entraîné
est la réponse naturelle à ce problème : il réutilise des caractéristiques visuelles apprises sur
ImageNet au lieu de les apprendre à partir de quelques dizaines de photos.

## Limites et pistes d'amélioration

- Dataset trop petit et bruité → collecter plusieurs centaines d'images par marque et les nettoyer.
- Learning rate du BaseModel très faible et peu d'époques → recherche d'hyperparamètres.
- ResNet18 entièrement gelé → dégeler les derniers blocs (fine-tuning).
- Ajouter une matrice de confusion et sauvegarder aussi le checkpoint du ResNet18.
- Fixer les graines aléatoires pour des résultats reproductibles.

## Ce que ce projet m'a appris

- Construire un pipeline deep learning de bout en bout, de la collecte des images à l'inférence.
- Manipuler `ImageFolder`, `DataLoader` et les transforms de torchvision.
- Écrire des boucles d'entraînement et d'évaluation propres (`model.train()` / `model.eval()`, `inference_mode`).
- Déboguer les dimensions d'un CNN (calcul de la taille d'entrée de la couche linéaire).
- Mesurer concrètement l'apport du transfert d'apprentissage quand les données manquent.

## Stack

Python 3.13 · PyTorch · torchvision · icrawler · Pillow · NumPy · Matplotlib · tqdm · torchinfo
