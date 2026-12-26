
# BRAIN TUMOR CLASSIFICATION USING LIGHTWEIGHT DEEP LEARNING MODELS
# CLASSIFICATION DES TUMEURS CÉRÉBRALES À L'AIDE DE MODÈLES LÉGERS DE DEEP LEARNING

### Comparative Evaluation of LightweightCNN, MobileNetV3-Small and ResNet18
### Étude comparative de LightweightCNN, MobileNetV3-Small et ResNet18

---

## PROJECT INFORMATION | INFORMATIONS SUR LE PROJET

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

## 1. PROJECT OVERVIEW | PRÉSENTATION DU PROJET

### English

This academic project investigates the classification of brain Magnetic Resonance Imaging (MRI) images into four categories using deep learning techniques.

Three convolutional neural network architectures are implemented and compared:

- LightweightCNN
- MobileNetV3-Small
- ResNet18

The objective is to evaluate classification performance, model compactness, computational efficiency and inference latency.

### Français

Ce projet académique porte sur la classification d'images d'IRM cérébrales en quatre catégories à l'aide de techniques de Deep Learning.

Trois architectures de réseaux de neurones convolutifs sont implémentées et comparées :

- LightweightCNN
- MobileNetV3-Small
- ResNet18

L'objectif est d'évaluer les performances de classification, la compacité des modèles, l'efficacité computationnelle et la latence d'inférence.

---

## 2. EXPERIMENTAL RESULTS | RÉSULTATS EXPÉRIMENTAUX

| Model / Modèle | Accuracy / Exactitude | Balanced Accuracy / Exactitude équilibrée | Macro F1 |
|---|---:|---:|---:|
| LightweightCNN | 45.94% | 47.62% | 43.91% |
| **MobileNetV3-Small** | **76.40%** | **75.69%** | **74.14%** |
| ResNet18 | 58.38% | 57.67% | 54.98% |

### Accuracy Comparison | Comparaison des performances

```mermaid
xychart-beta
    title "Accuracy / Exactitude (%)"
    x-axis ["LightweightCNN", "MobileNetV3-Small", "ResNet18"]
    y-axis "Percentage / Pourcentage" 0 --> 100
    bar [45.94, 76.40, 58.38]
```

### Model Complexity | Complexité des modèles

| Model / Modèle | Parameters / Paramètres | Checkpoint Size / Taille |
|---|---:|---:|
| LightweightCNN | 93,988 | 0.37 MB |
| MobileNetV3-Small | 1,521,956 | 5.94 MB |
| ResNet18 | 11,178,564 | 42.72 MB |

---

## 3. SCIENTIFIC LIMITATIONS | LIMITES SCIENTIFIQUES

### English

An exact-image comparison identified 213 repeated image contents between the supplied Training and Testing folders.

Therefore, the reported test metrics are descriptive results on the supplied partition and should not be interpreted as an unbiased estimate of generalization to independent patients.

Future work should prioritize duplicate-free and patient-independent evaluation, external validation and real-device deployment testing.

### Français

Une comparaison des images a permis d'identifier 213 contenus d'images identiques entre les dossiers Training et Testing fournis.

Par conséquent, les métriques présentées décrivent les résultats obtenus sur la partition fournie et ne constituent pas une estimation non biaisée de la généralisation à des patients indépendants.

Les travaux futurs devront privilégier une évaluation sans doublons, une séparation indépendante au niveau des patients, une validation externe et des tests de déploiement sur des appareils réels.

---

## 4. ACADEMIC DISCLAIMER | AVERTISSEMENT ACADÉMIQUE

### English

This project is intended exclusively for academic and experimental research. It is not a clinically validated medical device and must not be used for autonomous diagnosis or clinical decision-making.

### Français

Ce projet est destiné exclusivement à la recherche académique et expérimentale. Il ne constitue pas un dispositif médical cliniquement validé et ne doit pas être utilisé pour établir un diagnostic autonome ou prendre des décisions médicales.
