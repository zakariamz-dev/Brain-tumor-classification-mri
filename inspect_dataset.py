
from pathlib import Path
from PIL import Image
from collections import Counter

extensions = {".jpg", ".jpeg", ".png"}

for split in ["Training", "Testing"]:
    print(f"\n===== {split} =====")

    root = Path(split)

    for class_dir in sorted(root.iterdir()):
        if not class_dir.is_dir():
            continue

        files = [
            f for f in class_dir.rglob("*")
            if f.is_file() and f.suffix.lower() in extensions
        ]

        dimensions = Counter()
        invalid = 0

        for file in files:
            try:
                with Image.open(file) as img:
                    dimensions[img.size] += 1
                    img.verify()
            except Exception:
                invalid += 1

        print(f"\nClasse : {class_dir.name}")
        print(f"Images : {len(files)}")
        print(f"Dimensions : {dict(dimensions)}")
        print(f"Images illisibles : {invalid}")
