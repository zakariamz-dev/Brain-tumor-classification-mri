
from collections import defaultdict
from pathlib import Path
from PIL import Image
import hashlib

def image_hash(path):
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            content = str(img.size).encode() + img.tobytes()
            return hashlib.sha256(content).hexdigest()
    except Exception:
        return None

def collect_images(folder):
    result = defaultdict(lambda: defaultdict(list))

    for class_folder in Path(folder).iterdir():
        if not class_folder.is_dir():
            continue

        for path in class_folder.iterdir():
            if not path.is_file():
                continue

            h = image_hash(path)

            if h:
                result[class_folder.name][h].append(str(path))

    return result

training = collect_images("Training")
testing = collect_images("Testing")

total_unique = 0
total_train_files = 0
total_test_files = 0

print("\n===== BILAN DES DOUBLONS EXACTS =====")

for class_name in sorted(set(training) | set(testing)):

    train_hashes = training[class_name]
    test_hashes = testing[class_name]

    shared = set(train_hashes) & set(test_hashes)

    train_files = sum(len(train_hashes[h]) for h in shared)
    test_files = sum(len(test_hashes[h]) for h in shared)

    print(f"\nClasse : {class_name}")
    print("Contenus identiques distincts :", len(shared))
    print("Fichiers concernés Training :", train_files)
    print("Fichiers concernés Testing :", test_files)

    total_unique += len(shared)
    total_train_files += train_files
    total_test_files += test_files

print("\n===== TOTAL =====")
print("Contenus identiques distincts :", total_unique)
print("Fichiers concernés Training :", total_train_files)
print("Fichiers concernés Testing :", total_test_files)
