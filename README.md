# Brain Tumor Classification Using Lightweight Deep Learning Models

### Classification des tumeurs cérébrales à l'aide de modèles légers de Deep Learning

<p align="center">
  <strong>Tokat Gaziosmanpaşa University</strong><br>
  Master's Programme in Computer Engineering<br>
  Deep Learning and Applications — 2026–2027
</p>

---

## 1. Project Overview | Présentation du projet

### English

This academic project investigates the classification of brain MRI images into four categories:

- Glioma
- Meningioma
- No tumor
- Pituitary tumor

Three convolutional neural network architectures are compared:

1. **LightweightCNN** — a compact CNN designed for this project.
2. **MobileNetV3-Small** — a lightweight architecture initialized with pretrained ImageNet weights.
3. **ResNet18** — a residual network used as a reference model.

The comparison considers classification performance, model complexity, checkpoint size, and GPU inference latency.

This repository contains the source code, experiment scripts, evaluation utilities, visualizations, and project documentation. The original MRI dataset is not included in the repository.

### Français

Ce projet académique étudie la classification d'images cérébrales IRM en quatre catégories :

- Gliome
- Méningiome
- Absence de tumeur
- Tumeur hypophysaire

Trois architectures de réseaux de neurones convolutifs sont comparées :

1. **LightweightCNN** — un CNN compact conçu dans le cadre de ce projet.
2. **MobileNetV3-Small** — une architecture légère initialisée avec des poids pré-entraînés sur ImageNet.
3. **ResNet18** — un réseau résiduel utilisé comme modèle de référence.

La comparaison porte sur les performances de classification, la complexité des modèles, la taille des checkpoints et la latence d'inférence sur GPU.

Ce dépôt contient le code source, les scripts expérimentaux, les outils d'évaluation, les visualisations et la documentation du projet. Le jeu de données IRM original n'est pas inclus dans le dépôt.

---

## 2. Academic Context | Contexte académique

| Information | Details |
|---|---|
| University | Tokat Gaziosmanpaşa University |
| Department | Computer Engineering — Master's Program |
| Course | Deep Learning and Applications |
| Instructor | Assoc. Prof. Dr. Yasemin Çetin Kaya |
| Location | Tokat, Türkiye |
| Academic year | 2026–2027 |
| Project period | December 2026 |

---

## 3. Dataset | Jeu de données

The experiments use the **Brain Tumor Classification (MRI)** dataset published by Sartaj Bhuvaji and collaborators on Kaggle.

- Dataset: https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri
- DOI: https://doi.org/10.34740/KAGGLE/DSV/1183165

The dataset contains 3,264 images.

### Dataset distribution

| Class | Training | Testing | Total |
|---|---:|---:|---:|
| Glioma | 826 | 100 | 926 |
| Meningioma | 822 | 115 | 937 |
| No tumor | 395 | 105 | 500 |
| Pituitary | 827 | 74 | 901 |
| **Total** | **2,870** | **394** | **3,264** |

### Dataset visualization

![Dataset distribution](assets/figures/dataset_distribution.png)

### Expected local directory structure

```text
Brain-tumor-classification-mri/
├── Training/
│   ├── glioma_tumor/
│   ├── meningioma_tumor/
│   ├── no_tumor/
│   └── pituitary_tumor/
├── Testing/
│   ├── glioma_tumor/
│   ├── meningioma_tumor/
│   ├── no_tumor/
│   └── pituitary_tumor/
└── ...
```

**Dataset access and licensing:** Download the dataset from its original Kaggle page and review the license and terms supplied by the dataset publisher before using or redistributing the images. The presence of a software `LICENSE` file in a project folder does not, by itself, establish redistribution rights for the MRI images.

---

## 4. Experimental Methodology | Méthodologie expérimentale

- The original `Training` folder contains 2,870 images.
- The training data is split into training and validation subsets using a stratified 80%/20% split (`random_state=42`): 2,296 training images and 574 validation images.
- The original `Testing` folder contains 394 images and is used for the reported test evaluation.
- Weighted Cross-Entropy is used to address class imbalance.
- No data augmentation was used in the reported experiments.
- The best checkpoint is selected according to validation accuracy. Early stopping was not implemented.

### Input preprocessing

| Model | Input resolution | Preprocessing |
|---|---|---|
| LightweightCNN | 128 × 128 | Resize and tensor conversion |
| MobileNetV3-Small | 224 × 224 | Pretrained ImageNet transformations |
| ResNet18 | 224 × 224 | Pretrained ImageNet transformations |

---

## 5. Model Architectures | Architectures des modèles

### LightweightCNN

A compact convolutional network with three convolutional blocks:

- Conv2D + Batch Normalization + ReLU + MaxPooling
- Channel progression: 3 → 32 → 64 → 128
- Adaptive average pooling
- Dropout (0.3)
- Fully connected classification layer (128 → 4)

**Total parameters:** 93,988

### MobileNetV3-Small

- Initialized with pretrained ImageNet weights.
- Final classification layer adapted to four classes.
- In the main experiment, the feature extractor is frozen and the classifier is trained.
- A separate fine-tuning experiment is also included.

**Total parameters:** 1,521,956  
**Trainable parameters in the main frozen-feature experiment:** 594,948

### ResNet18

- Initialized with pretrained ImageNet weights.
- Final fully connected layer adapted to four classes.
- The reported experiment trains the final classification layer.

**Total parameters:** 11,178,564  
**Trainable parameters in the reported experiment:** 2,052

### Model complexity comparison

| Model | Total parameters | Checkpoint size |
|---|---:|---:|
| LightweightCNN | 93,988 | 0.37 MB |
| MobileNetV3-Small | 1,521,956 | 5.94 MB |
| ResNet18 | 11,178,564 | 42.72 MB |

![Model complexity comparison](assets/figures/model_complexity.png)

---

## 6. Experimental Results | Résultats expérimentaux

The following metrics were obtained on the original `Testing` folder (394 images):

### Classification performance

| Model | Accuracy | Balanced Accuracy | Macro F1 |
|---|---:|---:|---:|
| LightweightCNN | 45.94% | 47.62% | 43.91% |
| MobileNetV3-Small | **76.40%** | **75.69%** | **74.14%** |
| ResNet18 | 58.38% | 57.67% | 54.98% |

### Professional performance visualization

![Model performance comparison](assets/figures/model_performance.png)

### Performance summary

![Experimental performance summary table](assets/figures/performance_summary_table.png)

### GPU inference latency

Measurements were obtained on an NVIDIA GeForce RTX 4050 Laptop GPU:

| Model | Input resolution | Mean latency |
|---|---:|---:|
| LightweightCNN | 128 × 128 | 0.5343 ± 0.0185 ms/image |
| MobileNetV3-Small | 224 × 224 | 5.4222 ± 0.1242 ms/image |
| ResNet18 | 224 × 224 | 2.6307 ± 0.0831 ms/image |

![GPU inference latency](assets/figures/gpu_latency.png)

**Important:** The latency measurements use different input resolutions and measure GPU forward-pass time with input tensors already on the GPU. They are not a controlled, end-to-end comparison and do not represent complete application or smartphone latency.

### Main experimental observation

MobileNetV3-Small obtained the highest classification scores among the three evaluated models. LightweightCNN has substantially fewer parameters and a smaller checkpoint, but its classification performance is lower. ResNet18 provides an intermediate classification result with a larger model footprint.

---

## 7. Explainability and Error Analysis | Explicabilité et analyse des erreurs

Grad-CAM is used to visualize image regions that contribute to the predictions of the LightweightCNN model. The generated visualizations are intended for qualitative error analysis.

The Grad-CAM outputs include:

- `GradCAM_Professional_300dpi.png`
- `GradCAM_Professional.pdf`
- `gradcam_summary.csv`

These files are generated in the `gradcam_results/` directory when the corresponding analysis script is run.

Grad-CAM heatmaps do not provide clinically validated tumor boundaries, do not perform image segmentation, and must not be interpreted as diagnostic evidence.

---

## 8. Repository Structure | Structure du dépôt

The repository includes the main model, training, evaluation, visualization, and analysis scripts.

| File | Purpose |
|---|---|
| `main.py` | Main project execution script |
| `model.py` | LightweightCNN architecture |
| `mobilenet_model.py` | MobileNet model definition |
| `train.py` | LightweightCNN training |
| `train_mobilenet.py` | MobileNetV3-Small training |
| `train_resnet18.py` | ResNet18 training |
| `finetune_mobilenet.py` | MobileNet fine-tuning experiment |
| `evaluate.py` | LightweightCNN evaluation |
| `evaluate_mobilenet.py` | MobileNet evaluation |
| `evaluate_resnet18.py` | ResNet18 evaluation |
| `gradcam.py` | Grad-CAM analysis |
| `requirements.txt` | Python dependencies |

Additional scripts support dataset inspection, visualization, benchmarking, and environment checks.

The exact set of generated figures and result files may depend on which scripts have been executed.

---

## 9. Installation and Usage | Installation et utilisation

### Requirements

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pillow
- tqdm

The project dependencies are listed in `requirements.txt`.

### 1. Clone the repository

```bash
git clone https://github.com/zakariamz-dev/Brain-tumor-classification-mri.git
cd Brain-tumor-classification-mri
```

### 2. Create and activate a virtual environment

**Windows PowerShell:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Install a PyTorch and Torchvision build compatible with your operating system and hardware if the versions in the requirements file do not match your environment.

### 4. Add the dataset

Download the dataset from Kaggle and place the extracted `Training` and `Testing` folders in the project root, following the directory structure described above.

### 5. Run the scripts

Run the relevant script from the project root. For example:

```bash
python train.py
python evaluate.py
python gradcam.py
```

The repository also contains separate training and evaluation scripts for MobileNetV3-Small and ResNet18. Check each script's configuration before running it.

---

## 10. Limitations and Responsible Use | Limites et utilisation responsable

A duplicate-content audit found **213 unique image contents appearing in both the `Training` and `Testing` folders**. This overlap is a significant data-independence limitation and may affect the interpretation of the reported test scores.

Consequently:

- The reported Testing metrics are descriptive results for this dataset split.
- They should not be treated as a reliable estimate of generalization to independent patients.
- No patient-level independent split, external validation, prospective evaluation, or radiologist assessment was performed.
- The project is an academic image-classification experiment, not a medical device.
- The models must not be used to make clinical decisions or diagnose patients.

Future work should prioritize patient-level separation, removal or control of duplicate content, external validation, and deployment tests under a controlled protocol.

---

## 11. Author | Auteur

**Zakaria Kalile Mahamat**  
Master's Student in Computer Engineering  
Tokat Gaziosmanpaşa University  
Türkiye

---

## 12. Citation | Citation

If you use this repository in academic work, please cite the dataset and the relevant model or method publications. The dataset reference used in this project is:

S. Bhuvaji et al., “Brain Tumor Classification (MRI),” Kaggle, 2020.  
https://doi.org/10.34740/KAGGLE/DSV/1183165

---

## Acknowledgment | Remerciements

This project was developed as part of the **Deep Learning and Applications** course at Tokat Gaziosmanpaşa University.

Ce projet a été réalisé dans le cadre du cours **Deep Learning and Applications (Derin Öğrenme ve Uygulamaları)** à Tokat Gaziosmanpaşa Üniversitesi.