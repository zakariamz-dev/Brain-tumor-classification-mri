# Brain Tumor Classification Using Lightweight Deep Learning Models

## Classification des tumeurs cérébrales à l'aide de modèles légers de Deep Learning

---

<div align="center">

**Master's Project | Projet de Master**

**Computer Engineering | Génie Informatique**

Tokat Gaziosmanpaşa University  
Tokat, Türkiye

</div>

---

## 1. Project Overview | Présentation du projet

### English

This Master's project investigates the classification of brain MRI images using deep learning, with a particular focus on lightweight neural network architectures suitable for resource-constrained environments.

The main objective is to develop and evaluate a compact Convolutional Neural Network (CNN) and compare its performance with two established architectures: MobileNetV3-Small and ResNet18.

The models classify MRI images into four categories:

- Glioma tumor
- Meningioma tumor
- No tumor
- Pituitary tumor

The evaluation considers classification performance, model complexity, checkpoint size, inference latency, and visual interpretability.

### Français

Ce projet de Master porte sur la classification d'images IRM cérébrales à l'aide de techniques de Deep Learning, avec un intérêt particulier pour les architectures neuronales légères adaptées aux environnements disposant de ressources matérielles limitées.

L'objectif principal est de développer et d'évaluer un réseau de neurones convolutif compact (CNN), puis de comparer ses performances à celles de deux architectures reconnues : MobileNetV3-Small et ResNet18.

Les modèles classifient les images IRM en quatre catégories :

- Tumeur gliome
- Tumeur méningiome
- Absence de tumeur
- Tumeur hypophysaire

L'évaluation porte sur les performances de classification, la complexité des modèles, la taille des fichiers de poids, la latence d'inférence et l'interprétabilité visuelle.

---

## 2. Research Objectives | Objectifs de recherche

The project aims to:

1. Develop a lightweight CNN architecture for brain MRI classification.
2. Compare the lightweight model with MobileNetV3-Small and ResNet18.
3. Evaluate classification performance using Accuracy, Balanced Accuracy, and Macro F1-score.
4. Analyze model complexity through parameter count and checkpoint size.
5. Measure GPU inference latency under specified input resolutions.
6. Investigate model predictions using Gradient-weighted Class Activation Mapping (Grad-CAM).

---

## 3. Dataset | Jeu de données

The experiments use the **Brain Tumor Classification (MRI)** dataset published by Sartaj Bhuvaji on Kaggle.

**Dataset source:**  
https://www.kaggle.com/datasets/sartajbhuvaji/brain-tumor-classification-mri

**Dataset DOI:**  
https://doi.org/10.34740/KAGGLE/DSV/1183165

### Dataset summary

| Partition | Number of images |
|---|---:|
| Training | 2,870 |
| Testing | 394 |
| **Total** | **3,264** |

### Class distribution

| Class | Training | Testing | Total |
|---|---:|---:|---:|
| Glioma | 826 | 100 | 926 |
| Meningioma | 822 | 115 | 937 |
| No tumor | 395 | 105 | 500 |
| Pituitary | 827 | 74 | 901 |
| **Total** | **2,870** | **394** | **3,264** |

The original Training and Testing partitions were preserved. A stratified validation subset was created from the Training partition.

**Important dataset limitation:** A duplicate-content audit identified 213 identical image contents shared between the Training and Testing partitions. This potential data leakage may influence the reported test performance. Consequently, the results should not be interpreted as evidence of independent-patient generalization.

---

## 4. Methodology | Méthodologie

### 4.1 Data preprocessing

The experimental pipeline includes:

- Loading MRI images from the original dataset partitions.
- Resizing images to the selected input resolution.
- Converting images into tensors.
- Applying the required normalization.
- Encoding the four target classes.
- Creating a stratified training-validation split.

### 4.2 Training configuration

| Parameter | Configuration |
|---|---|
| Validation strategy | Stratified split |
| Training-validation ratio | 80% / 20% |
| Random state | 42 |
| Loss function | Weighted Cross-Entropy Loss |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Batch size | 32 |
| Maximum epochs | 20 |
| LightweightCNN input size | 128 × 128 |

The best model checkpoint was selected according to validation performance.

### 4.3 Model architectures

**LightweightCNN**

A compact CNN developed for this project, consisting of three convolutional blocks with Batch Normalization, ReLU activation and Max Pooling, followed by Adaptive Average Pooling, Dropout and a fully connected classification layer.

**MobileNetV3-Small**

A mobile-oriented architecture designed to provide efficient feature extraction with relatively low computational requirements.

**ResNet18**

A residual convolutional neural network used as a comparative reference architecture.

---

## 5. Experimental Results | Résultats expérimentaux

### 5.1 Classification performance

The following table reports the experimental results obtained on the supplied Testing partition.

| Model | Accuracy | Balanced Accuracy | Macro F1-score |
|---|---:|---:|---:|
| LightweightCNN | 45.94% | 47.62% | 43.91% |
| MobileNetV3-Small | **76.40%** | **75.69%** | **74.14%** |
| ResNet18 | 58.38% | 57.67% | 54.98% |

MobileNetV3-Small achieved the strongest classification performance among the three evaluated models.

### 5.2 Model complexity

| Model | Parameters | Checkpoint size |
|---|---:|---:|
| LightweightCNN | 93,988 | 0.37 MB |
| MobileNetV3-Small | 1,521,956 | 5.94 MB |
| ResNet18 | 11,178,564 | 42.72 MB |

The proposed LightweightCNN has the smallest parameter count and checkpoint size, illustrating its compact architecture.

### 5.3 Inference performance

Reported GPU inference measurements at an input resolution of 128 × 128:

| Model | Input resolution | GPU latency |
|---|---|---:|
| LightweightCNN | 128 × 128 | 0.5343 ms/image |
| MobileNetV3-Small | 128 × 128 | 5.079 ms/image |

A comparable 128 × 128 latency measurement for ResNet18 is not reported here.

### 5.4 Hardware environment

| Component | Configuration |
|---|---|
| GPU | NVIDIA GeForce RTX 4050 Laptop GPU |
| CUDA | Enabled |
| Deep learning framework | PyTorch |
| Acceleration | GPU-based inference |

---

## 6. Scientific Visualizations | Visualisations scientifiques

The figures are intended to present the experimental findings in a consistent scientific editorial style, using a navy, turquoise and white palette.

All figure files should be stored in:

`assets/figures/`

### Figure 1. Dataset distribution

![Dataset distribution](assets/figures/01_dataset_distribution.png)

*Figure 1. Distribution of MRI images across the four classes in the original Training and Testing partitions.*

### Figure 2. Classification performance

![Classification performance](assets/figures/02_classification_performance.png)

*Figure 2. Comparison of Accuracy, Balanced Accuracy and Macro F1-score across the three evaluated models.*

### Figure 3. Model complexity

![Model complexity](assets/figures/03_model_complexity.png)

*Figure 3. Comparison of the number of trainable parameters. A logarithmic scale is used to make the differences easier to interpret.*

### Figure 4. Checkpoint size

![Checkpoint size](assets/figures/04_checkpoint_size.png)

*Figure 4. Comparison of the serialized model checkpoint sizes.*

### Figure 5. Inference latency

![Inference latency](assets/figures/05_inference_latency.png)

*Figure 5. Reported GPU inference latency at 128 × 128 resolution for the models with available matching measurements.*

---

## 7. Model Interpretability | Interprétabilité des modèles

Grad-CAM (Gradient-weighted Class Activation Mapping) was used to investigate the image regions contributing to the model's predictions.

This visualization technique provides qualitative insight into the spatial activation patterns associated with the predicted classes.

The analysis is intended to support model inspection and error analysis. It does not constitute a clinical validation or demonstrate that the model identifies medically meaningful regions.

The generated Grad-CAM visualizations are available in the project results directory when included in the repository.

---

## 8. Discussion | Discussion

The experiments reveal a trade-off between model compactness and classification performance.

LightweightCNN achieved the lowest parameter count and checkpoint size. It also demonstrated low reported GPU inference latency at 128 × 128 resolution. However, its classification performance was substantially lower than that of MobileNetV3-Small.

MobileNetV3-Small achieved the best Accuracy, Balanced Accuracy and Macro F1-score among the evaluated models, while maintaining a considerably smaller checkpoint than ResNet18.

ResNet18 provided intermediate classification performance but had the largest parameter count and checkpoint size.

These findings suggest that MobileNetV3-Small offers the strongest overall classification performance in the current experimental comparison. Nevertheless, the dataset's duplicate-content issue and the absence of independent-patient validation limit the conclusions that can be drawn about generalization.

---

## 9. Limitations | Limites de l'étude

The following limitations must be considered:

- The experiments use a single publicly available dataset.
- The duplicate-content audit identified 213 identical image contents across the Training and Testing partitions.
- The reported test results may therefore be affected by potential data leakage.
- The dataset does not establish independent-patient separation.
- The experiments do not constitute clinical validation.
- GPU latency measurements depend on the hardware and benchmarking conditions.
- Grad-CAM provides qualitative visual explanations and does not establish clinical interpretability.

Further research should investigate duplicate-free partitions, patient-level separation where metadata permits, external validation datasets and deployment on resource-constrained hardware.

---

## 10. Project Structure | Structure du projet

```text
Brain-tumor-classification-mri/
│
├── Training/
├── Testing/
│
├── assets/
│   └── figures/
│       ├── 01_dataset_distribution.png
│       ├── 02_classification_performance.png
│       ├── 03_model_complexity.png
│       ├── 04_checkpoint_size.png
│       └── 05_inference_latency.png
│
├── gradcam_results/
│
├── models/
│
├── train.py
├── test.py
├── gradcam.py
├── benchmark.py
├── requirements.txt
├── README.md
└── .gitignore
```

*Note: The structure above illustrates the intended organization. Only files actually present in the repository should be considered available.*

---

## 11. Technologies and Tools | Technologies et outils

- Python
- PyTorch
- Torchvision
- NumPy
- Pandas
- Scikit-learn
- Matplotlib
- Seaborn
- Pillow
- CUDA
- Visual Studio Code
- Git and GitHub

---

## 12. Reproducibility | Reproductibilité

To reproduce the experiments:

1. Clone the repository.
2. Prepare the dataset in the required directory structure.
3. Install the dependencies.
4. Verify the CUDA environment if GPU acceleration is required.
5. Run the training and evaluation scripts.

Install dependencies:

```bash
pip install -r requirements.txt
```

The dataset and trained model checkpoints are not included in the repository. Users must obtain the dataset from its original source and comply with its applicable terms of use.

---

## 13. Repository and Documentation | Dépôt et documentation

The source code and project documentation are available on GitHub:

**GitHub repository:**  
https://github.com/zakariamz-dev/Brain-tumor-classification-mri

The repository is intended to provide access to the implementation, experimental methodology and documentation necessary to understand the project.

---

## 14. Academic Information | Informations académiques

**University:** Tokat Gaziosmanpaşa University  
**Department:** Computer Engineering  
**Project:** Brain Tumor Classification Using Lightweight Deep Learning Models  
**Course:** Deep Learning and Its Applications

**Course Instructor:** Doç. Dr. Yasemin Çetin Kaya  
**Thesis Supervisor:** Doç. Dr. Özkan İNİK

**Academic Level:** Master's Degree

---

## 15. Conclusion | Conclusion

### English

This project evaluated three deep learning architectures for the classification of brain MRI images into four categories.

The experimental results demonstrate that MobileNetV3-Small achieved the highest classification performance, with an Accuracy of 76.40% and a Macro F1-score of 74.14%.

The proposed LightweightCNN demonstrated a substantially smaller architecture, with 93,988 parameters and a checkpoint size of 0.37 MB. However, its classification performance remains limited in the current experimental setting.

The findings highlight the importance of evaluating both predictive performance and computational efficiency when developing lightweight deep learning models.

Further validation using duplicate-free and independently separated datasets is necessary before drawing conclusions about clinical applicability.

### Français

Ce projet a évalué trois architectures de Deep Learning pour la classification d'images IRM cérébrales en quatre catégories.

Les résultats expérimentaux montrent que MobileNetV3-Small a obtenu les meilleures performances de classification, avec une Accuracy de 76,40 % et un Macro F1-score de 74,14 %.

Le modèle LightweightCNN développé dans le cadre de ce projet présente une architecture nettement plus compacte, avec 93 988 paramètres et une taille de fichier de 0,37 MB. Toutefois, ses performances de classification restent limitées dans les conditions expérimentales actuelles.

Ces résultats soulignent l'importance d'évaluer conjointement les performances prédictives et l'efficacité computationnelle lors du développement de modèles légers de Deep Learning.

Des validations supplémentaires sur des partitions sans doublons et indépendantes sont nécessaires avant toute conclusion concernant une éventuelle application clinique.

---

## References | Références

1. Bhuvaji, S. et al., *Brain Tumor Classification (MRI) Dataset*, Kaggle.  
   https://doi.org/10.34740/KAGGLE/DSV/1183165

2. Howard, A. et al., *Searching for MobileNetV3*, Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV), 2019.

3. He, K., Zhang, X., Ren, S., and Sun, J., *Deep Residual Learning for Image Recognition*, Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (CVPR), 2016.

4. Selvaraju, R. R. et al., *Grad-CAM: Visual Explanations from Deep Networks via Gradient-based Localization*, International Journal of Computer Vision, 2019.

---

<div align="center">

**Master's Research Project | Projet de recherche de Master**

Tokat Gaziosmanpaşa University  
Tokat, Türkiye

</div>