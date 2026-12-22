
import hashlib
from pathlib import Path
from collections import defaultdict
from sklearn.model_selection import train_test_split
from torchvision import datasets
from torchvision import transforms

def image_hash(path):
    from PIL import Image
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            data = str(img.size).encode() + img.tobytes()
            return hashlib.sha256(data).hexdigest()
    except Exception:
        return None

# Reconstituer exactement le découpage utilisé dans train.py
dataset = datasets.ImageFolder(
    root="Training",
    transform=transforms.ToTensor()
)

indices = list(range(len(dataset)))
labels = dataset.targets

train_indices, val_indices = train_test_split(
    indices,
    test_size=0.20,
    random_state=42,
    stratify=labels
)

# Associer chaque empreinte à ses fichiers
hashes = {}
for index, (_, path) in enumerate(dataset.samples):
    h = image_hash(path)
    if h:
        hashes[index] = h

train_hashes = defaultdict(list)
val_hashes = defaultdict(list)

for index in train_indices:
    if index in hashes:
        train_hashes[hashes[index]].append(dataset.samples[index][1])

for index in val_indices:
    if index in hashes:
        val_hashes[hashes[index]].append(dataset.samples[index][1])

# Rechercher les images identiques entre les deux sous-ensembles
common_hashes = set(train_hashes) & set(val_hashes)

print("\n===== AUDIT TRAINING / VALIDATION =====")
print("Images Training :", len(train_indices))
print("Images Validation :", len(val_indices))
print("Contenus identiques présents dans les deux :", len(common_hashes))

files_train = sum(len(train_hashes[h]) for h in common_hashes)
files_val = sum(len(val_hashes[h]) for h in common_hashes)

print("Fichiers concernés côté Training :", files_train)
print("Fichiers concernés côté Validation :", files_val)

for h in list(common_hashes)[:10]:
    print("\nImage identique :")
    print("Training :", train_hashes[h])
    print("Validation :", val_hashes[h])

print("\nAudit terminé.")
