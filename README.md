
# Brain Tumor Classification Using Lightweight Deep Learning Models

## Classification des tumeurs cérébrales à l'aide de modèles légers de Deep Learning

---

<div align="center">

**Master's Project | Projet de Master**

[![Python](https://img.shields.io/badge/Python-3.x-blue?logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-orange?logo=pytorch)](https://pytorch.org/)
[![Computer Vision](https://img.shields.io/badge/Field-Computer%20Vision-purple)]()
[![Academic Project](https://img.shields.io/badge/Project-Academic-green)]()

</div>

## Project Information | Informations sur le projet

| English | Français |
|---|---|
| **Author:** Zakaria Kalile Mahamat | **Auteur :** Zakaria Kalile Mahamat |
| **Student ID:** `259120696` | **N° étudiant :** `259120696` |
| **Scholarship:** Türkiye Scholarships (YTB), Government of Türkiye | **Bourse :** Türkiye Scholarships (YTB), gouvernement de Türkiye |
| **Project Supervisor:** Doç. Dr. Özkan İnik | **Directeur du projet :** Doç. Dr. Özkan İnik |
| **Course Instructor:** Doç. Dr. Yasemin Çetin Kaya | **Enseignante :** Doç. Dr. Yasemin Çetin Kaya |
| **University:** Tokat Gaziosmanpaşa University | **Université :** Tokat Gaziosmanpaşa Üniversitesi |
| **Faculty:** Faculty of Engineering and Architecture | **Faculté :** Faculté d'ingénierie et d'architecture |
| **Programme:** Master's Programme in Computer Engineering | **Programme :** Master en génie informatique |
| **Location and Date:** Tokat, Türkiye — December 2026 | **Lieu et date :** Tokat, Türkiye — décembre 2026 |

---

## 1. Project Overview | Présentation du projet

### English

This academic project focuses on brain tumor classification using Magnetic Resonance Imaging (MRI) images and deep learning techniques.

The main objective is to develop and evaluate a lightweight Convolutional Neural Network (CNN) for classifying brain MRI images into four categories. Its performance is compared with two pretrained architectures: MobileNetV3-Small and ResNet18.

The comparative evaluation considers classification performance, model complexity, storage requirements, and inference time.

Additionally, Grad-CAM (Gradient-weighted Class Activation Mapping) is used to visualize image regions contributing to the model's predictions and provide an interpretability component.

### Français

Ce projet académique porte sur la classification des tumeurs cérébrales à partir d'images d'Imagerie par Résonance Magnétique (IRM), en utilisant des techniques de Deep Learning.

L'objectif principal est de développer et d'évaluer un réseau de neurones convolutif (CNN) léger capable de classer les images IRM cérébrales en quatre catégories. Ses performances sont comparées à celles de deux architectures préentraînées : MobileNetV3-Small et ResNet18.

L'évaluation comparative prend en compte les performances de classification, la complexité des modèles, leur taille de stockage et leur temps d'inférence.

En complément, la méthode Grad-CAM (Gradient-weighted Class Activation Mapping) est utilisée pour visualiser les régions des images contribuant aux prédictions du modèle et apporter une dimension interprétable à l'étude.

---

## 2. Dataset | Jeu de données

### English

The project uses the SARTAJ Brain Tumor MRI dataset:

https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri

The dataset contains 3,264 MRI images divided into four classes:

- Glioma Tumor
- Meningioma Tumor
- No Tumor
- Pituitary Tumor

The original dataset organization is preserved:

- Training: 2,870 images.
- Testing: 394 images.

### Dataset Distribution | Répartition du jeu de données

| Class | Training | Testing | Total |
|---|---:|---:|---:|
| Glioma Tumor | 826 | 100 | 926 |
| Meningioma Tumor | 822 | 115 | 937 |
| No Tumor | 395 | 105 | 500 |
| Pituitary Tumor | 827 | 74 | 901 |
| **Total** | **2,870** | **394** | **3,264** |

### Dataset Distribution Chart

```mermaid
xychart-beta
    title "Training Dataset Distribution"
    x-axis ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
    y-axis "Number of Images" 0 --> 900
    bar [826, 822, 395, 827]
```

```mermaid
xychart-beta
    title "Testing Dataset Distribution"
    x-axis ["Glioma", "Meningioma", "No Tumor", "Pituitary"]
    y-axis "Number of Images" 0 --> 130
    bar [100, 115, 105, 74]
```

Dataset directory structure:

```text
Dataset/
├── Training/
│   ├── glioma_tumor/
│   ├── meningioma_tumor/
│   ├── no_tumor/
│   └── pituitary_tumor/
│
└── Testing/
    ├── glioma_tumor/
    ├── meningioma_tumor/
    ├── no_tumor/
    └── pituitary_tumor/
```

### Français

Le projet utilise le jeu de données SARTAJ Brain Tumor MRI :

https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri

Ce jeu de données contient 3 264 images IRM réparties en quatre classes :

- Glioma Tumor : tumeur gliome.
- Meningioma Tumor : tumeur méningiome.
- No Tumor : absence de tumeur.
- Pituitary Tumor : tumeur hypophysaire.

La répartition originale du jeu de données est conservée :

- Training : 2 870 images.
- Testing : 394 images.

### Répartition détaillée

| Classe | Training | Testing | Total |
|---|---:|---:|---:|
| Tumeur gliome | 826 | 100 | 926 |
| Tumeur méningiome | 822 | 115 | 937 |
| Absence de tumeur | 395 | 105 | 500 |
| Tumeur hypophysaire | 827 | 74 | 901 |
| **Total** | **2 870** | **394** | **3 264** |

---

## 3. Project Structure | Structure du projet

The repository is organized into model architectures, training scripts, evaluation tools, dataset analysis utilities, benchmarking scripts, and Grad-CAM visualizations.

Le dépôt est organisé autour des architectures de modèles, des scripts d'entraînement, des outils d'évaluation, de l'analyse des données, des tests de performance et des visualisations Grad-CAM.

```text
Brain-tumor-classification-mri/
│
├── README.md
├── requirements.txt
├── .gitignore
│
├── MODEL ARCHITECTURES
│   ├── model.py
│   ├── mobilenet_model.py
│   └── main.py
│
├── MODEL TRAINING
│   ├── train.py
│   ├── train_mobilenet.py
│   ├── train_resnet18.py
│   └── finetune_mobilenet.py
│
├── MODEL EVALUATION
│   ├── evaluate.py
│   ├── evaluate_mobilenet.py
│   ├── evaluate_resnet18.py
│   └── test_model.py
│
├── EXPLAINABLE AI
│   ├── gradcam.py
│   └── gradcam_results/
│       ├── GradCAM_Professional_300dpi.png
│       ├── GradCAM_Professional.pdf
│       └── gradcam_summary.csv
│
├── DATASET ANALYSIS
│   ├── prepare_dataset.py
│   ├── inspect_dataset.py
│   ├── visualize_dataset.py
│   ├── check_splits.py
│   ├── check_duplicates.py
│   ├── check_duplicates_summary.py
│   ├── check_internal_duplicates.py
│   ├── audit_data_leakage.py
│   └── compare_images.py
│
├── PERFORMANCE BENCHMARKING
│   ├── benchmark_final.py
│   ├── benchmark_gpu_latency.py
│   ├── benchmark_gpu_precise.py
│   ├── benchmark_same_resolution.py
│   ├── benchmark_models.py
│   ├── compare_model_sizes.py
│   ├── check_gpu.py
│   └── check_mobilenet.py
│
└── VISUALIZATION RESULTS
    ├── comparison_training_testing.png
    ├── confusion_matrix.png
    ├── confusion_matrix_mobilenet.png
    ├── confusion_matrix_resnet18.png
    └── dataset_visualization.png
```

### Main Components | Principaux composants

| Component | Description |
|---|---|
| `model.py` | Custom LightweightCNN architecture |
| `mobilenet_model.py` | MobileNetV3-Small model implementation |
| `main.py` | Main project execution script |
| `train.py` | LightweightCNN training |
| `train_mobilenet.py` | MobileNetV3-Small training |
| `train_resnet18.py` | ResNet18 training |
| `finetune_mobilenet.py` | MobileNetV3-Small fine-tuning |
| `evaluate.py` | LightweightCNN evaluation |
| `evaluate_mobilenet.py` | MobileNetV3-Small evaluation |
| `evaluate_resnet18.py` | ResNet18 evaluation |
| `gradcam.py` | Grad-CAM visualization |
| `gradcam_results/` | Generated Grad-CAM figures and summary |
| `prepare_dataset.py` | Dataset preparation |
| `audit_data_leakage.py` | Data leakage investigation |
| `benchmark_*.py` | Model performance benchmarking |
| `requirements.txt` | Python dependencies |
| `.gitignore` | Git exclusion rules |

**Important:** The original MRI dataset directories (`Training/` and `Testing/`), the virtual environment (`.venv/`), and trained model checkpoints (`.pth` and `.pt`) are excluded from this GitHub repository.

**Important :** Les répertoires originaux du jeu de données IRM (`Training/` et `Testing/`), l'environnement virtuel (`.venv/`) ainsi que les checkpoints des modèles entraînés (`.pth` et `.pt`) sont exclus de ce dépôt GitHub.

---

## 4. Models | Modèles utilisés

### English

Three deep learning models are evaluated:

1. **LightweightCNN:** A custom lightweight convolutional neural network developed for this project, containing 93,988 parameters.
2. **MobileNetV3-Small:** A pretrained lightweight CNN used as a transfer learning baseline.
3. **ResNet18:** A pretrained residual neural network used as another comparative baseline.

LightweightCNN is the proposed model, while MobileNetV3-Small and ResNet18 are used for comparative evaluation.

### Français

Trois modèles de Deep Learning sont évalués :

1. **LightweightCNN :** un réseau de neurones convolutif léger personnalisé, développé dans le cadre de ce projet et comportant 93 988 paramètres.
2. **MobileNetV3-Small :** un CNN léger préentraîné, utilisé comme modèle de référence en apprentissage par transfert.
3. **ResNet18 :** un réseau neuronal résiduel préentraîné, utilisé comme deuxième modèle de comparaison.

LightweightCNN constitue le modèle proposé, tandis que MobileNetV3-Small et ResNet18 servent de modèles de référence pour l'évaluation comparative.

### Model Complexity Comparison | Comparaison de la complexité des modèles

| Model | Parameters | Checkpoint Size |
|---|---:|---:|
| LightweightCNN | 93,988 | 0.37 MB |
| MobileNetV3-Small | 1,521,956 | 5.94 MB |
| ResNet18 | 11,178,564 | 42.72 MB |

```mermaid
xychart-beta
    title "Number of Model Parameters"
    x-axis ["LightweightCNN", "MobileNetV3-Small", "ResNet18"]
    y-axis "Parameters (Millions)" 0 --> 12
    bar [0.093988, 1.521956, 11.178564]
```

---

## 5. Experimental Results | Résultats expérimentaux

### English

The following results were obtained on the Testing dataset:

| Model | Accuracy | Balanced Accuracy | Macro F1-score |
|---|---:|---:|---:|
| LightweightCNN | 45.94% | 47.62% | 43.91% |
| MobileNetV3-Small | 76.40% | 75.69% | 74.14% |
| ResNet18 | 58.38% | 57.67% | 54.98% |

LightweightCNN has the smallest model size among the evaluated architectures, with approximately 93,988 parameters and a checkpoint size of 0.37 MB.

MobileNetV3-Small achieved the highest classification performance among the three evaluated models.

These results illustrate the trade-off between model compactness and classification performance.

### Accuracy Comparison

```mermaid
xychart-beta
    title "Accuracy Comparison"
    x-axis ["LightweightCNN", "MobileNetV3-Small", "ResNet18"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [45.94, 76.40, 58.38]
```

### Balanced Accuracy Comparison

```mermaid
xychart-beta
    title "Balanced Accuracy Comparison"
    x-axis ["LightweightCNN", "MobileNetV3-Small", "ResNet18"]
    y-axis "Balanced Accuracy (%)" 0 --> 100
    bar [47.62, 75.69, 57.67]
```

### Macro F1-score Comparison

```mermaid
xychart-beta
    title "Macro F1-score Comparison"
    x-axis ["LightweightCNN", "MobileNetV3-Small", "ResNet18"]
    y-axis "Macro F1-score (%)" 0 --> 100
    bar [43.91, 74.14, 54.98]
```

### Comparative Performance Table

| Evaluation Metric | LightweightCNN | MobileNetV3-Small | ResNet18 | Best Result |
|---|---:|---:|---:|---|
| Accuracy | 45.94% | **76.40%** | 58.38% | MobileNetV3-Small |
| Balanced Accuracy | 47.62% | **75.69%** | 57.67% | MobileNetV3-Small |
| Macro F1-score | 43.91% | **74.14%** | 54.98% | MobileNetV3-Small |

### Français

Les résultats suivants ont été obtenus sur le jeu de données Testing :

| Modèle | Accuracy | Balanced Accuracy | Score F1 macro |
|---|---:|---:|---:|
| LightweightCNN | 45,94 % | 47,62 % | 43,91 % |
| MobileNetV3-Small | 76,40 % | 75,69 % | 74,14 % |
| ResNet18 | 58,38 % | 57,67 % | 54,98 % |

LightweightCNN présente la taille de modèle la plus réduite parmi les architectures évaluées, avec 93 988 paramètres et un fichier de poids de 0,37 MB.

MobileNetV3-Small obtient les meilleures performances de classification parmi les trois modèles évalués.

Ces résultats mettent en évidence le compromis entre la compacité du modèle et ses performances de classification.

### Comparaison de l'Accuracy

```mermaid
xychart-beta
    title "Comparaison de l'Accuracy"
    x-axis ["LightweightCNN", "MobileNetV3-Small", "ResNet18"]
    y-axis "Accuracy (%)" 0 --> 100
    bar [45.94, 76.40, 58.38]
```

### Comparaison de la Balanced Accuracy

```mermaid
xychart-beta
    title "Comparaison de la Balanced Accuracy"
    x-axis ["LightweightCNN", "MobileNetV3-Small", "ResNet18"]
    y-axis "Balanced Accuracy (%)" 0 --> 100
    bar [47.62, 75.69, 57.67]
```

### Comparaison du Macro F1-score

```mermaid
xychart-beta
    title "Comparaison du Macro F1-score"
    x-axis ["LightweightCNN", "MobileNetV3-Small", "ResNet18"]
    y-axis "Macro F1-score (%)" 0 --> 100
    bar [43.91, 74.14, 54.98]
```

### Tableau comparatif des performances

| Métrique | LightweightCNN | MobileNetV3-Small | ResNet18 | Meilleur résultat |
|---|---:|---:|---:|---|
| Accuracy | 45,94 % | **76,40 %** | 58,38 % | MobileNetV3-Small |
| Balanced Accuracy | 47,62 % | **75,69 %** | 57,67 % | MobileNetV3-Small |
| Macro F1-score | 43,91 % | **74,14 %** | 54,98 % | MobileNetV3-Small |

---

## 6. Technologies | Technologies utilisées

### English

The project uses the following technologies and libraries:

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pillow
- CUDA (when a compatible NVIDIA GPU is available)

### Français

Le projet repose sur les technologies et bibliothèques suivantes :

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pillow
- CUDA (lorsqu'un GPU NVIDIA compatible est disponible)

### Experimental Environment | Environnement expérimental

| Component | Configuration |
|---|---|
| Programming Language | Python |
| Deep Learning Framework | PyTorch |
| Computer Vision Library | Torchvision |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| CUDA | Enabled |
| Development Environment | Visual Studio Code |

| Composant | Configuration |
|---|---|
| Langage de programmation | Python |
| Framework de Deep Learning | PyTorch |
| Bibliothèque de vision par ordinateur | Torchvision |
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| CUDA | Activé |
| Environnement de développement | Visual Studio Code |

---

## 7. Installation | Installation

### English

**Step 1 — Create a virtual environment**

```bash
python -m venv .venv
```

**Step 2 — Activate the environment on Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Step 3 — Install the required dependencies**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**PyTorch and CUDA compatibility**

For GPU acceleration, install a compatible PyTorch and Torchvision configuration according to the official installation instructions.

Official website:

https://pytorch.org/get-started/locally/

### Français

**Étape 1 — Créer un environnement virtuel**

```bash
python -m venv .venv
```

**Étape 2 — Activer l'environnement sous Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**Étape 3 — Installer les dépendances nécessaires**

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

**Compatibilité PyTorch et CUDA**

Pour bénéficier de l'accélération GPU, il convient d'installer une configuration compatible de PyTorch et Torchvision en suivant les instructions officielles.

Site officiel :

https://pytorch.org/get-started/locally/

---

## 8. Execution | Exécution du projet

### English

The following commands correspond to the main experimental stages. Execute only scripts available in the project directory.

**Train the proposed LightweightCNN model:**

```bash
python train.py
```

**Evaluate the models:**

```bash
python evaluate.py
python evaluate_mobilenet.py
python evaluate_resnet18.py
```

**Check GPU availability:**

```bash
python check_gpu.py
```

**Run inference benchmarking:**

```bash
python benchmark_final.py
```

**Generate Grad-CAM visualizations:**

```bash
python gradcam.py
```

Some evaluation and visualization scripts require their corresponding trained model checkpoints.

### Français

Les commandes suivantes correspondent aux principales étapes expérimentales. Exécuter uniquement les scripts présents dans le répertoire du projet.

**Entraîner le modèle LightweightCNN proposé :**

```bash
python train.py
```

**Évaluer les modèles :**

```bash
python evaluate.py
python evaluate_mobilenet.py
python evaluate_resnet18.py
```

**Vérifier la disponibilité du GPU :**

```bash
python check_gpu.py
```

**Exécuter les tests de temps d'inférence :**

```bash
python benchmark_final.py
```

**Générer les visualisations Grad-CAM :**

```bash
python gradcam.py
```

Certains scripts d'évaluation et de visualisation nécessitent les fichiers de poids correspondants.

---

## 9. Evaluation Metrics | Métriques d'évaluation

### English

The models are evaluated using the following metrics:

- Accuracy
- Precision
- Recall
- F1-score
- Macro F1-score
- Balanced Accuracy
- Confusion Matrix
- Number of Parameters
- Model Storage Size
- Inference Time

These metrics provide complementary information about classification performance and computational efficiency.

### Français

Les modèles sont évalués à l'aide des métriques suivantes :

- Exactitude (Accuracy)
- Précision (Precision)
- Rappel (Recall)
- Score F1
- Score F1 macro
- Exactitude équilibrée (Balanced Accuracy)
- Matrice de confusion
- Nombre de paramètres
- Taille de stockage du modèle
- Temps d'inférence

Ces métriques fournissent des informations complémentaires sur les performances de classification et l'efficacité computationnelle.

---

## 10. Model Efficiency and Benchmarking | Efficacité et tests de performance des modèles

### English

The project also evaluates model efficiency through parameter count, checkpoint size and inference latency.

The recorded checkpoint sizes are:

| Model | Parameters | Checkpoint Size |
|---|---:|---:|
| LightweightCNN | 93,988 | 0.37 MB |
| MobileNetV3-Small | 1,521,956 | 5.94 MB |
| ResNet18 | 11,178,564 | 42.72 MB |

The following inference latency measurements were recorded:

| Model | Input Resolution | Mean Inference Latency |
|---|---:|---:|
| LightweightCNN | 128 × 128 | 0.5343 ms/image |
| MobileNetV3-Small | 128 × 128 | 5.079 ms/image |

The measurements depend on hardware and benchmark implementation. They should not be interpreted as universal inference times or as validated performance on mobile devices.

### Français

Le projet évalue également l'efficacité des modèles à travers le nombre de paramètres, la taille des checkpoints et la latence d'inférence.

Les tailles de checkpoints enregistrées sont les suivantes :

| Modèle | Paramètres | Taille du checkpoint |
|---|---:|---:|
| LightweightCNN | 93 988 | 0,37 MB |
| MobileNetV3-Small | 1 521 956 | 5,94 MB |
| ResNet18 | 11 178 564 | 42,72 MB |

Les mesures de latence d'inférence enregistrées sont les suivantes :

| Modèle | Résolution d'entrée | Latence moyenne |
|---|---:|---:|
| LightweightCNN | 128 × 128 | 0,5343 ms/image |
| MobileNetV3-Small | 128 × 128 | 5,079 ms/image |

Ces mesures dépendent du matériel et de l'implémentation du benchmark. Elles ne doivent pas être interprétées comme des temps d'inférence universels ni comme des performances validées sur des appareils mobiles.

---

## 11. Explainability with Grad-CAM | Explicabilité avec Grad-CAM

### English

Grad-CAM (Gradient-weighted Class Activation Mapping) is used to visualize image regions contributing to the model's predictions.

The generated heatmaps provide a qualitative interpretation of the spatial information influencing the classification output.

The project includes professional Grad-CAM visualizations and a summary file when these generated artifacts are available in the repository.

Grad-CAM is used as an interpretability tool and does not constitute tumor segmentation or clinical validation.

### Français

Grad-CAM (Gradient-weighted Class Activation Mapping) est utilisée pour visualiser les régions des images contribuant aux prédictions du modèle.

Les cartes thermiques générées permettent une interprétation qualitative des informations spatiales qui influencent le résultat de classification.

Le projet comprend des visualisations Grad-CAM professionnelles ainsi qu'un fichier récapitulatif lorsque ces éléments générés sont disponibles dans le dépôt.

Grad-CAM est utilisée comme outil d'interprétabilité et ne constitue ni une segmentation tumorale ni une validation clinique.

---

## 12. Research Scope and Limitations | Portée et limites de la recherche

### English

This project is an academic research prototype for brain MRI image classification. It is not a clinically validated diagnostic system and must not be used to make medical decisions.

The experiments revealed 213 unique identical image contents shared between the Training and Testing directories. This potential data leakage may affect the reliability of the evaluation results and should be considered when interpreting model performance.

The reported inference times are hardware-dependent benchmark measurements and do not represent validated deployment performance on mobile devices.

Grad-CAM visualizations provide an interpretation of image regions contributing to model predictions. They should not be considered clinically validated tumor localization or segmentation results.

### Français

Ce projet constitue un prototype de recherche académique consacré à la classification d'images IRM cérébrales. Il ne s'agit pas d'un système de diagnostic cliniquement validé et il ne doit pas être utilisé pour prendre des décisions médicales.

Les expériences ont révélé 213 contenus d'images identiques partagés entre les répertoires Training et Testing. Cette possible fuite de données (*data leakage*) peut affecter la fiabilité des résultats d'évaluation et doit être prise en compte lors de l'interprétation des performances des modèles.

Les temps d'inférence présentés dépendent du matériel utilisé et ne représentent pas des performances de déploiement validées sur des appareils mobiles.

Les visualisations Grad-CAM permettent d'interpréter les régions des images contribuant aux prédictions du modèle. Elles ne doivent pas être considérées comme des résultats de localisation ou de segmentation tumorale cliniquement validés.

---

## 13. Dataset Attribution and Citation | Attribution et citation du jeu de données

### English

The dataset used in this project is the SARTAJ Brain Tumor Classification (MRI) dataset.

**Dataset source:**

https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri

**DOI:**

https://doi.org/10.34740/KAGGLE/DSV/1183165

Before redistributing or publishing the MRI images, consult the current dataset license and usage conditions on the original Kaggle page.

A software license belonging to a project dependency does not establish the license of the medical-image dataset.

### Français

Le jeu de données utilisé dans ce projet est le jeu de données SARTAJ Brain Tumor Classification (MRI).

**Source du jeu de données :**

https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri

**DOI :**

https://doi.org/10.34740/KAGGLE/DSV/1183165

Avant toute redistribution ou publication des images IRM, il est nécessaire de consulter la licence et les conditions d'utilisation actuellement applicables sur la page Kaggle originale.

Une licence logicielle appartenant à une dépendance du projet ne détermine pas la licence du jeu de données d'images médicales.

---

## 14. Academic Disclaimer | Avertissement académique

### English

This project is intended exclusively for academic and experimental research.

It is not a clinically validated medical device and must not be used for autonomous diagnosis, patient management or clinical decision-making.

All reported results should be interpreted in light of the dataset and evaluation limitations described in this documentation.

### Français

Ce projet est destiné exclusivement à la recherche académique et expérimentale.

Il ne constitue pas un dispositif médical cliniquement validé et ne doit pas être utilisé pour établir un diagnostic autonome, assurer la prise en charge de patients ou prendre des décisions cliniques.

Tous les résultats présentés doivent être interprétés en tenant compte des limites du jeu de données et des conditions d'évaluation décrites dans cette documentation.

---

## 15. Author and Academic Context | Auteur et contexte académique

### English

**Author:** Zakaria Kalile Mahamat  
**Student ID:** `259120696`  
**Scholarship:** Türkiye Scholarships (YTB), Government of Türkiye  
**Project Supervisor:** Doç. Dr. Özkan İnik  
**Course Instructor:** Doç. Dr. Yasemin Çetin Kaya  
**University:** Tokat Gaziosmanpaşa University  
**Faculty:** Faculty of Engineering and Architecture  
**Programme:** Master's Programme in Computer Engineering  
**Location:** Tokat, Türkiye  
**Date:** December 2026

### Français

**Auteur :** Zakaria Kalile Mahamat  
**N° étudiant :** `259120696`  
**Bourse :** Türkiye Scholarships (YTB), gouvernement de Türkiye  
**Directeur du projet :** Doç. Dr. Özkan İnik  
**Enseignante :** Doç. Dr. Yasemin Çetin Kaya  
**Université :** Tokat Gaziosmanpaşa Üniversitesi  
**Faculté :** Faculté d'ingénierie et d'architecture  
**Programme :** Master en génie informatique  
**Lieu :** Tokat, Türkiye  
**Date :** Décembre 2026

---

<div align="center">

**Developed by Zakaria Kalile Mahamat**

**Master's Programme in Computer Engineering**

Tokat Gaziosmanpaşa University

**Tokat, Türkiye — December 2026**

---

**Projet académique | Academic Project**

</div>
