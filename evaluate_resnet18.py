
import torch
import torch.nn as nn
from torchvision import datasets, models
from torchvision.models import ResNet18_Weights
from torch.utils.data import DataLoader

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix
)

import matplotlib.pyplot as plt
import seaborn as sns

# =====================================
# 1. CONFIGURATION
# =====================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

weights = ResNet18_Weights.DEFAULT
transform = weights.transforms()

test_dataset = datasets.ImageFolder(
    root="Testing",
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=32,
    shuffle=False,
    num_workers=0
)

class_names = test_dataset.classes

print("Appareil utilisé :", device)
print("Classes :", class_names)
print("Nombre d'images Testing :", len(test_dataset))

# =====================================
# 2. CHARGEMENT DU MODÈLE
# =====================================

model = models.resnet18(weights=None)

model.fc = nn.Linear(
    model.fc.in_features,
    len(class_names)
)

checkpoint = torch.load(
    "best_resnet18.pth",
    map_location="cpu",
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

model = model.to(device)
model.eval()

# =====================================
# 3. ÉVALUATION
# =====================================

all_predictions = []
all_labels = []

with torch.inference_mode():

    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )

# =====================================
# 4. MÉTRIQUES
# =====================================

accuracy = accuracy_score(
    all_labels,
    all_predictions
)

balanced_acc = balanced_accuracy_score(
    all_labels,
    all_predictions
)

macro_f1 = f1_score(
    all_labels,
    all_predictions,
    average="macro"
)

print("\n===== RÉSULTATS RESNET18 =====")

print(f"Accuracy : {accuracy * 100:.2f}%")

print(
    f"Balanced Accuracy : "
    f"{balanced_acc * 100:.2f}%"
)

print(f"Macro F1 : {macro_f1 * 100:.2f}%")

print("\n===== CLASSIFICATION REPORT =====")

print(
    classification_report(
        all_labels,
        all_predictions,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
)

# =====================================
# 5. MATRICE DE CONFUSION
# =====================================

cm = confusion_matrix(
    all_labels,
    all_predictions
)

print("\n===== MATRICE DE CONFUSION =====")
print(cm)

plt.figure(figsize=(8, 6))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Prédictions")
plt.ylabel("Vraies classes")
plt.title("Matrice de confusion - ResNet18")

plt.tight_layout()
plt.savefig("confusion_matrix_resnet18.png", dpi=300)
plt.show()

print("\nMatrice sauvegardée.")
