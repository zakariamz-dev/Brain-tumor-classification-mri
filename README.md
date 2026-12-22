# Brain Tumor Classification Using Lightweight Deep Learning Models

## Classification des tumeurs cérébrales à l'aide de modèles légers de Deep Learning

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

## 10. Research Scope and Limitations | Portée et limites de la recherche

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

## 11. Author and Academic Context | Auteur et contexte académique

**University:** Tokat Gaziosmanpaşa University  
**Department:** Computer Engineering  
**Course:** Apprentissage profond et ses applications  
**Academic Year:** 2026–2027

**Université :** Tokat Gaziosmanpaşa Üniversitesi  
**Département :** Génie informatique  
**Cours :** Apprentissage profond et ses applications  
**Année universitaire :** 2026–2027

---

**Academic Project | Projet académique**

**Brain Tumor Classification Using Lightweight Deep Learning Models**

Tokat Gaziosmanpaşa University  
Department of Computer Engineering  
Academic Year 2026–2027