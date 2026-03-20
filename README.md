<<<<<<< HEAD
# 🚗 Mini Projet Deep Learning – Classification de voitures

## 📌 Objectif

Ce projet a pour objectif de construire un pipeline complet de **Computer Vision** permettant de classifier des images de voitures en 4 catégories :

* BMW
* Mercedes
* Tesla
* Toyota

L’objectif principal n’est pas la performance finale, mais la **maîtrise du pipeline de bout en bout**, incluant :

* collecte de données
* preprocessing et augmentation
* création d’un dataset PyTorch personnalisé
* entraînement d’un modèle CNN personnalisé et comparaison avec un modèle de type ResNet18
* prédictions sur de nouvelles images

---

## 📁 Structure du projet


mini_projet/
├── data/ # Images brutes et splitées
│ ├── train/
│ └── test/
├── src/ # Scripts Python
│ ├── train.py # Entraînement des modèles
│ ├── dataset.py # Chargement et transformation du dataset
│ ├── utils.py # Fonctions utilitaires (make_prediction, accuracy, etc.)
│ └── prediction.py # Génération de prédictions et visualisation
├── outputs/ # Modèles sauvegardés
│ └── models/
├── plots/ # Visualisations (facultatif)
├── README.md
└── requirements.txt


---

## 📊 Dataset

### 🔽 Collecte des données

Les images ont été collectées automatiquement à l’aide de **icrawler (BingImageCrawler)**.  
Chaque classe contient environ 100 images, ce qui constitue un dataset **très limité**.

### 🧹 Préparation des données

* Organisation en structure :


data/
├── train/
└── test/


* Split : **80% train / 20% test**

### 🖼️ Transformations appliquées

#### Train :

* Resize (64x64) ou (224x224 pour ResNet)
* RandomHorizontalFlip
* RandomRotation
* Conversion en tensor

#### Test :

* Resize (64x64) ou (224x224 pour ResNet)
* Conversion en tensor

---

## ⚙️ Pipeline PyTorch

* Utilisation de `datasets.ImageFolder`
* Chargement via `DataLoader`
* Batch size : 32
* Séparation en train et test
* Calcul des métriques via fonctions utilitaires

---

## 🧠 Modèles

### 1️⃣ BaseModel (TinyVGG simplifié)

* 2 blocs convolutionnels :

  * Conv2D + ReLU
  * Conv2D + ReLU
  * MaxPooling
* Flatten
* Fully Connected Layer
* Entrée : 3 channels
* Sortie : 4 classes

### 2️⃣ ResNet18 (Transfer Learning)

* Pré-entraîné sur ImageNet
* Dernière couche fully connected adaptée à 4 classes
* Comparaison des performances avec le BaseModel

---

## 🖥️ Scripts principaux

* `train.py` : entraînement des modèles, suivi des metrics par epoch, sauvegarde des checkpoints
* `dataset.py` : chargement, split et transformations du dataset
* `utils.py` : fonctions utilitaires (accuracy, make_prediction, etc.)
* `prediction.py` : sélection aléatoire d’images test, génération de prédictions et visualisation avec la classe vraie et prédite

---

## 📉 Résultats

> Avec le BaseModel sur dataset réduit (~128 images train) :

| Metric         | Valeur  |
| -------------- | ------- |
| Train Accuracy | ~25-40% |
| Test Accuracy  | ~0-55%  |

> Les valeurs exactes varient selon l’epoch et le batch aléatoire.

---

## ⚠️ Limitations

* Dataset très petit (~128 images train)
* Données bruitées (web scraping)
* Classes visuellement proches
* Modèles simples pour apprentissage
* Learning rate faible

---

## 🚀 Améliorations possibles

* Augmenter fortement la taille du dataset
* Nettoyer les données (images incorrectes)
* Normalisation et augmentation avancée
* Transfer Learning et fine-tuning
* Augmentation du nombre d’epochs
* Comparaison entre plusieurs architectures

---

## 🎯 Ce que j’ai appris

* Construction complète d’un pipeline Deep Learning
* Gestion de datasets personnalisés en PyTorch
* Data augmentation
* Debugging PyTorch (shapes, loss, inference mode)
* Visualisation des prédictions et interprétation des erreurs
* Impact de la qualité des données sur les performances

---

## 🛠️ Stack technique

* Python 3.13
* PyTorch
* Torchvision
* Matplotlib
* icrawler

---

## 📎 Auteur

Projet réalisé dans un objectif d’apprentissage du Deep Learning appliqué à la vision par ordinateur.
=======
# mini_car_classification
Mini projet Deep Learning pour classifier 4 marques de voitures via PyTorch et CNN personnalisée.
>>>>>>> 8888e69fdb29853ec7d7378093c3e723b6c6670a
