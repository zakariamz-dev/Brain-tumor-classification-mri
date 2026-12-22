
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from sklearn.model_selection import train_test_split
from collections import Counter
from model import LightweightCNN

# 1. Configuration
IMAGE_SIZE = 128
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Appareil utilisé :", device)

# 2. Préparation des images
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

# 3. Chargement des données
full_dataset = datasets.ImageFolder(
    root="Training",
    transform=transform
)

class_names = full_dataset.classes
labels = full_dataset.targets

# 4. Séparation entraînement / validation
indices = list(range(len(full_dataset)))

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

# 5. Poids des classes
train_labels = [labels[i] for i in train_indices]
class_counts = Counter(train_labels)

class_weights = torch.tensor(
    [
        len(train_labels) / (len(class_names) * class_counts[i])
        for i in range(len(class_names))
    ],
    dtype=torch.float32
).to(device)

# 6. Création du modèle
model = LightweightCNN(num_classes=len(class_names)).to(device)

criterion = nn.CrossEntropyLoss(weight=class_weights)

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

# 7. Entraînement
best_val_accuracy = 0.0

print("\nDébut de l'entraînement...\n")

for epoch in range(EPOCHS):

    model.train()
    train_loss = 0.0
    train_correct = 0
    train_total = 0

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
        train_total += targets.size(0)

    train_loss /= train_total
    train_accuracy = 100 * train_correct / train_total

    # 8. Validation
    model.eval()
    val_loss = 0.0
    val_correct = 0
    val_total = 0

    with torch.no_grad():
        for images, targets in val_loader:

            images = images.to(device)
            targets = targets.to(device)

            outputs = model(images)
            loss = criterion(outputs, targets)

            val_loss += loss.item() * images.size(0)

            predictions = outputs.argmax(dim=1)
            val_correct += (predictions == targets).sum().item()
            val_total += targets.size(0)

    val_loss /= val_total
    val_accuracy = 100 * val_correct / val_total

    print(
        f"Epoch [{epoch + 1}/{EPOCHS}] "
        f"Train Loss: {train_loss:.4f} | "
        f"Train Acc: {train_accuracy:.2f}% | "
        f"Val Loss: {val_loss:.4f} | "
        f"Val Acc: {val_accuracy:.2f}%"
    )

    # 9. Sauvegarder le meilleur modèle
    if val_accuracy > best_val_accuracy:
        best_val_accuracy = val_accuracy

        torch.save({
            "model_state_dict": model.state_dict(),
            "class_names": class_names,
            "epoch": epoch + 1,
            "val_accuracy": val_accuracy
        }, "best_model.pth")

        print("  -> Meilleur modèle sauvegardé !")

print("\nEntraînement terminé.")
print(f"Meilleure précision validation : {best_val_accuracy:.2f}%")
