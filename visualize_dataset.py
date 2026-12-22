
from pathlib import Path
import random
import matplotlib.pyplot as plt
from PIL import Image

# Dossier contenant les images d'entraînement
dataset_path = Path("Training")

# Classes du dataset
classes = [
    "glioma_tumor",
    "meningioma_tumor",
    "no_tumor",
    "pituitary_tumor"
]

# Reproductibilité
random.seed(42)

# Création de la figure
fig, axes = plt.subplots(2, 4, figsize=(14, 7))

for col, class_name in enumerate(classes):

    folder = dataset_path / class_name

    images = list(folder.glob("*.jpg"))
    selected_images = random.sample(images, 2)

    for row, image_path in enumerate(selected_images):

        image = Image.open(image_path).convert("RGB")

        axes[row, col].imshow(image)
        axes[row, col].set_title(class_name)
        axes[row, col].axis("off")

plt.tight_layout()
plt.savefig("dataset_visualization.png", dpi=150)
plt.show()

print("Visualisation terminée.")
print("Image enregistrée : dataset_visualization.png")
