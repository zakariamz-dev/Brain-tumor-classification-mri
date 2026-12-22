
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

# Paramètres
IMAGE_SIZE = 128
BATCH_SIZE = 32

# Transformations des images
transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])

# Chargement du dataset d'entraînement
train_dataset = datasets.ImageFolder(
    root="Training",
    transform=transform
)

# Chargement du dataset de test
test_dataset = datasets.ImageFolder(
    root="Testing",
    transform=transform
)

# Vérification des classes
print("Classes :", train_dataset.classes)
print("Nombre d'images Training :", len(train_dataset))
print("Nombre d'images Testing :", len(test_dataset))

# Création des DataLoaders
train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Vérification d'un batch
images, labels = next(iter(train_loader))

print("\nDimensions des images :", images.shape)
print("Dimensions des labels :", labels.shape)
print("Valeur minimale :", images.min().item())
print("Valeur maximale :", images.max().item())

print("\nPréparation du dataset terminée !")
