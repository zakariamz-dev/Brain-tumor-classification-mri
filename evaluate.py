
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from model import LightweightCNN

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    balanced_accuracy_score,
    f1_score
)

import matplotlib.pyplot as plt
import seaborn as sns


# 1. Configuration
IMAGE_SIZE = 128
BATCH_SIZE = 32

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Appareil utilisé :", device)


# 2. Préparation des images de test
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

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

print("\nClasses :", class_names)
print("Nombre total d'images :", len(test_dataset))


# 3. Chargement du meilleur modèle
checkpoint = torch.load(
    "best_model.pth",
    map_location=device,
    weights_only=True
)

model = LightweightCNN(
    num_classes=len(class_names)
).to(device)

model.load_state_dict(
    checkpoint["model_state_dict"]
)

model.eval()

print("\nMeilleur modèle chargé.")
print("Époque sélectionnée :", checkpoint["epoch"])
print("Précision validation :", checkpoint["val_accuracy"])


# 4. Prédictions sur le jeu de test
all_predictions = []
all_labels = []

with torch.inference_mode():
    for images, labels in test_loader:

        images = images.to(device)

        outputs = model(images)
        predictions = outputs.argmax(dim=1)

        all_predictions.extend(
            predictions.cpu().numpy()
        )

        all_labels.extend(
            labels.numpy()
        )


# 5. Calcul des métriques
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

print("\n===== RÉSULTATS SUR TESTING =====")
print("Nombre d'images :", len(test_dataset))

print(f"Accuracy : {accuracy * 100:.2f}%")

print(
    f"Balanced Accuracy : {balanced_acc * 100:.2f}%"
)

print(
    f"Macro F1-score : {macro_f1 * 100:.2f}%"
)


# 6. Rapport de classification par classe
print("\n===== RAPPORT PAR CLASSE =====")

print(
    classification_report(
        all_labels,
        all_predictions,
        labels=list(range(len(class_names))),
        target_names=class_names,
        digits=4,
        zero_division=0
    )
)


# 7. Calcul et affichage de la matrice de confusion
cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(len(class_names)))
)

print("\n===== MATRICE DE CONFUSION =====")
print(cm)

print("\nOrdre des classes :")
for index, name in enumerate(class_names):
    print(f"{index} : {name}")


# 8. Visualisation de la matrice de confusion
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

plt.title(
    "Matrice de confusion - LightweightCNN"
)

plt.tight_layout()

plt.savefig(
    "confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

plt.show()


# 9. Fin de l'évaluation
print("\nMatrice enregistrée : confusion_matrix.png")
print("\nÉvaluation terminée !")
