
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, models
from sklearn.model_selection import train_test_split
from collections import Counter

# Configuration
BATCH_SIZE = 32
EPOCHS = 10
BACKBONE_LR = 0.00001
CLASSIFIER_LR = 0.0001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Appareil utilisé :", device)

# Même prétraitement que la première expérience
weights = models.MobileNet_V3_Small_Weights.DEFAULT
transform = weights.transforms()

# Charger le dataset
full_dataset = datasets.ImageFolder(
    root="Training",
    transform=transform
)

class_names = full_dataset.classes
labels = full_dataset.targets
indices = list(range(len(full_dataset)))

# Reproduire exactement le même découpage
train_indices, val_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

train_dataset = Subset(full_dataset, train_indices)
val_dataset = Subset(full_dataset, val_indices)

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

# Calcul des poids des classes
train_labels = [labels[i] for i in train_indices]
class_counts = Counter(train_labels)

class_weights = torch.tensor(
    [
        len(train_labels) /
        (len(class_names) * class_counts[i])
        for i in range(len(class_names))
    ],
    dtype=torch.float32
).to(device)

# Reconstruire MobileNetV3-Small
model = models.mobilenet_v3_small(weights=None)
model.classifier[3] = nn.Linear(1024, len(class_names))

# Charger le meilleur modèle de la première phase
checkpoint = torch.load(
    "best_mobilenet_frozen.pth",
    map_location=device,
    weights_only=True
)

model.load_state_dict(checkpoint["model_state_dict"])

print(
    "Modèle initial chargé depuis l'époque :",
    checkpoint["epoch"]
)

# Geler toutes les couches
for param in model.parameters():
    param.requires_grad = False

# Dégeler les deux derniers blocs du backbone
for param in model.features[-2:].parameters():
    param.requires_grad = True

# Garder le classificateur entraînable
for param in model.classifier.parameters():
    param.requires_grad = True

model = model.to(device)

# Afficher le nombre de paramètres entraînables
trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("Paramètres entraînables :", trainable_params)

# Fonction de perte
criterion = nn.CrossEntropyLoss(weight=class_weights)

# Deux taux d'apprentissage différents
optimizer = torch.optim.Adam(
    [
        {
            "params": model.features[-2:].parameters(),
            "lr": BACKBONE_LR
        },
        {
            "params": model.classifier.parameters(),
            "lr": CLASSIFIER_LR
        }
    ]
)

best_val_accuracy = 0.0

print("\n===== DÉBUT DU FINE-TUNING =====")
print("Images entraînement :", len(train_dataset))
print("Images validation :", len(val_dataset))

for epoch in range(EPOCHS):

    model.train()

    # Les anciens blocs restent gelés et en mode évaluation
    model.features[:-2].eval()

    train_loss = 0.0
    train_correct = 0

    for images, targets in train_loader:

        images = images.to(device)
        targets = targets.to(device)

        optimizer.zero_grad()

        outputs = model(images)
        loss = criterion(outputs, targets)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * images.size(0)

        predictions = outputs.argmax(dim=1)
        train_correct += (predictions == targets).sum().item()

    train_loss /= len(train_dataset)
    train_accuracy = train_correct / len(train_dataset)

    # Validation
    model.eval()

    val_loss = 0.0
    val_correct = 0

    with torch.no_grad():

        for images, targets in val_loader:

            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)
            loss = criterion(outputs, targets)

            val_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            val_correct += (predictions == targets).sum().item()

    val_loss /= len(val_dataset)
    val_accuracy = val_correct / len(val_dataset)

    print(
        f"Epoch [{epoch+1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} "
        f"Train Acc: {train_accuracy*100:.2f}% "
        f"Val Loss: {val_loss:.4f} "
        f"Val Acc: {val_accuracy*100:.2f}%"
    )

    # Sauvegarder le meilleur modèle de fine-tuning
    if val_accuracy > best_val_accuracy:

        best_val_accuracy = val_accuracy

        torch.save(
            {
                "model_state_dict": model.state_dict(),
                "class_names": class_names,
                "epoch": epoch + 1,
                "val_accuracy": val_accuracy
            },
            "best_mobilenet_finetuned.pth"
        )

        print("Meilleur modèle sauvegardé.")

print("\n===== FINE-TUNING TERMINÉ =====")
print(
    "Meilleure précision validation :",
    f"{best_val_accuracy*100:.2f}%"
)
