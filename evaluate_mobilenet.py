
import torch
import torch.nn as nn
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time

from torchvision import datasets, models
from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score
)

# Configuration
BATCH_SIZE = 32

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Appareil utilisé :", device)

# Prétraitement MobileNet
weights = models.MobileNet_V3_Small_Weights.DEFAULT
transform = weights.transforms()

# Charger le dossier Testing
test_dataset = datasets.ImageFolder(
    root="Testing",
    transform=transform
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

class_names = test_dataset.classes

# Reconstruire le modèle
model = models.mobilenet_v3_small(weights=None)
model.classifier[3] = nn.Linear(1024, len(class_names))

# Charger le meilleur modèle gelé
checkpoint = torch.load(
    "best_mobilenet_frozen.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])
model = model.to(device)
model.eval()

print("\n===== MODÈLE ÉVALUÉ =====")
print("Modèle : MobileNetV3-Small")
print("Époque optimale :", checkpoint["epoch"])
print("Validation :", f"{checkpoint['val_accuracy']*100:.2f}%")
print("Classes :", class_names)

# Nombre de paramètres
total_params = sum(p.numel() for p in model.parameters())

print("Nombre total de paramètres :", total_params)

# Évaluation
all_predictions = []
all_targets = []

inference_times = []

with torch.no_grad():

    for images, targets in test_loader:

        images = images.to(device)

        if device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()

        outputs = model(images)

        if device.type == "cuda":
            torch.cuda.synchronize()

        elapsed = time.perf_counter() - start_time

        inference_times.append(elapsed / images.size(0))

        predictions = outputs.argmax(dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_targets.extend(targets.numpy())

# Calcul des métriques
accuracy = accuracy_score(all_targets, all_predictions)

balanced_acc = balanced_accuracy_score(
    all_targets,
    all_predictions
)

macro_f1 = f1_score(
    all_targets,
    all_predictions,
    average="macro"
)

print("\n===== RÉSULTATS SUR TESTING =====")
print("Accuracy :", f"{accuracy*100:.2f}%")
print("Balanced Accuracy :", f"{balanced_acc*100:.2f}%")
print("Macro F1-score :", f"{macro_f1*100:.2f}%")

print("\n===== RAPPORT PAR CLASSE =====")

print(
    classification_report(
        all_targets,
        all_predictions,
        target_names=class_names,
        digits=4,
        zero_division=0
    )
)

# Matrice de confusion
cm = confusion_matrix(
    all_targets,
    all_predictions
)

print("\nMatrice de confusion :")
print(cm)

plt.figure(figsize=(9, 7))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=class_names,
    yticklabels=class_names
)

plt.xlabel("Classe prédite")
plt.ylabel("Classe réelle")
plt.title("Matrice de confusion - MobileNetV3-Small")
plt.tight_layout()

plt.savefig("confusion_matrix_mobilenet.png", dpi=300)
plt.show()

# Temps d'inférence
mean_time = np.mean(inference_times)

print("\n===== TEMPS D'INFÉRENCE =====")
print("Temps moyen par image :", f"{mean_time*1000:.2f} ms")
print("Images par seconde :", f"{1/mean_time:.2f}")

print("\nÉvaluation terminée.")
