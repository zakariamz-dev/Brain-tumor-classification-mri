
import hashlib
from pathlib import Path
from PIL import Image

folders = ["Training", "Testing"]

def image_hash(path):
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            content = str(img.size).encode() + img.tobytes()
            return hashlib.sha256(content).hexdigest()
    except Exception:
        return None

training_images = {}
testing_images = {}

for folder in folders:
    for class_folder in Path(folder).iterdir():
        if not class_folder.is_dir():
            continue

        for path in class_folder.iterdir():
            if not path.is_file():
                continue

            h = image_hash(path)

            if h is None:
                continue

            if folder == "Training":
                training_images.setdefault(h, []).append(
                    (class_folder.name, str(path))
                )
            else:
                testing_images.setdefault(h, []).append(
                    (class_folder.name, str(path))
                )

duplicates = []

for h, train_files in training_images.items():
    if h in testing_images:
        for train_file in train_files:
            for test_file in testing_images[h]:
                duplicates.append((train_file, test_file))

print("\n===== DOUBLONS TRAINING / TESTING =====")

if duplicates:
    for train_file, test_file in duplicates:
        print("\nImage identique détectée :")
        print("Training :", train_file)
        print("Testing  :", test_file)

    print("\nNombre de correspondances :", len(duplicates))
else:
    print("Aucun doublon exact détecté.")

print("\nVérification terminée.")
