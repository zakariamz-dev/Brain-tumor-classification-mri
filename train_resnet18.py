
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models
from torchvision.models import ResNet18_Weights

from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

import numpy as np

# ==========================================
# 1. CONFIGURATION
# ==========================================

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

BATCH_SIZE = 32
EPOCHS = 15
LEARNING_RATE = 0.001
RANDOM_STATE = 42

print("Appareil utilisé :", device)

# ==========================================
# 2. PRÉTRAITEMENT
# ==========================================

weights = ResNet18_Weights.DEFAULT
transform = weights.transforms()

dataset = datasets.ImageFolder(
    root="Training",
    transform=transform
)

class_names = dataset.classes
labels = np.array(dataset.targets)
indices = np.arange(len(dataset))

print("\nClasses :", class_names)
print("Nombre total d'images :", len(dataset))

# ==========================================
# 3. DÉCOUPAGE TRAIN / VALIDATION
# ==========================================

train_indices, val_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=labels
)

train_dataset = Subset(dataset, train_indices)
val_dataset = Subset(dataset, val_indices)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

print("\nImages entraînement :", len(train_dataset))
print("Images validation :", len(val_dataset))

# ==========================================
# 4. POIDS DES CLASSES
# ==========================================

class_weights = compute_class_weight(
    class_weight="balanced",
    classes=np.unique(labels[train_indices]),
    y=labels[train_indices]
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32
).to(device)

# ==========================================
# 5. CHARGEMENT RESNET18
# ==========================================

model = models.resnet18(weights=weights)

# Geler les couches préentraînées
for param in model.parameters():
    param.requires_grad = False

# Remplacer la couche finale
model.fc = nn.Linear(
    model.fc.in_features,
    len(class_names)
)

model = model.to(device)

total_params = sum(
    p.numel() for p in model.parameters()
)

trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("\n===== ARCHITECTURE RESNET18 =====")
print("Paramètres totaux :", total_params)
print("Paramètres entraînables :", trainable_params)

# ==========================================
# 6. FONCTION DE PERTE ET OPTIMISEUR
# ==========================================

criterion = nn.CrossEntropyLoss(
    weight=class_weights
)

optimizer = torch.optim.Adam(
    model.fc.parameters(),
    lr=LEARNING_RATE
)

# ==========================================
# 7. ENTRAÎNEMENT
# ==========================================

best_val_accuracy = 0.0

for epoch in range(EPOCHS):

    # Backbone gelé en mode évaluation
    model.eval()
    model.fc.train()

    running_loss = 0.0
    correct = 0
    total = 0

    for images, targets in train_loader:

        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        outputs = model(images)

        loss = criterion(outputs, targets)

        loss.backward()
        optimizer.step()

        running_loss += loss.item()

        _, predicted = torch.max(outputs, 1)

        total += targets.size(0)
        correct += (predicted == targets).sum().item()

    train_accuracy = 100 * correct / total
    train_loss = running_loss / len(train_loader)

    # ======================================
    # 8. VALIDATION
    # ======================================

    model.eval()

    val_correct = 0
    val_total = 0

    with torch.no_grad():

        for images, targets in val_loader:

            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)

            _, predicted = torch.max(outputs, 1)

            val_total += targets.size(0)
            val_correct += (
                predicted == targets
            ).sum().item()

    val_accuracy = 100 * val_correct / val_total

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Loss: {train_loss:.4f} "
        f"Train: {train_accuracy:.2f}% "
        f"Val: {val_accuracy:.2f}%"
    )

    # ======================================
    # 9. SAUVEGARDE DU MEILLEUR MODÈLE
    # ======================================

    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "epoch": epoch + 1,
                "val_accuracy": val_accuracy
            },
            "best_resnet18.pth"
        )

        print("Meilleur modèle sauvegardé.")

print("\n===== ENTRAÎNEMENT TERMINÉ =====")
print(
    f"Meilleure validation : "
    f"{best_val_accuracy:.2f}%"
)
print("Modèle : best_resnet18.pth")
