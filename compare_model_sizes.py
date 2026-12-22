
import os

files = [
    "best_model.pth",
    "best_mobilenet_frozen.pth",
    "best_resnet18.pth"
]

print("\n===== TAILLE DES MODÈLES =====")

for file in files:

    if os.path.exists(file):

        size_bytes = os.path.getsize(file)
        size_mb = size_bytes / (1024 * 1024)

        print(
            f"{file} : "
            f"{size_mb:.2f} MB"
        )

    else:
        print(f"Fichier introuvable : {file}")
