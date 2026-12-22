
import hashlib
from pathlib import Path
from collections import defaultdict

def image_hash(path):
    from PIL import Image

    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
            data = str(img.size).encode() + img.tobytes()
            return hashlib.sha256(data).hexdigest()
    except Exception:
        return None

for folder in ["Training", "Testing"]:

    print(f"\n===== {folder} =====")

    hashes = defaultdict(list)

    for class_folder in Path(folder).iterdir():
        if not class_folder.is_dir():
            continue

        for path in class_folder.iterdir():
            if path.is_file():
                h = image_hash(path)

                if h:
                    hashes[h].append(
                        (class_folder.name, str(path))
                    )

    duplicated_groups = [
        files for files in hashes.values()
        if len(files) > 1
    ]

    duplicated_files = sum(
        len(files) for files in duplicated_groups
    )

    print("Groupes de doublons :", len(duplicated_groups))
    print("Fichiers concernés :", duplicated_files)

    for files in duplicated_groups[:10]:
        print("\nGroupe identique :")
        for file in files:
            print(file)

print("\nVérification terminée.")
