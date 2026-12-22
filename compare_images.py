
import random
import matplotlib.pyplot as plt
from PIL import Image
from pathlib import Path

random.seed(42)

classes = [
    "glioma_tumor",
    "meningioma_tumor",
    "no_tumor",
    "pituitary_tumor"
]

fig, axes = plt.subplots(4, 4, figsize=(12, 12))

for row, class_name in enumerate(classes):

    for col, folder in enumerate(["Training", "Testing"]):

        image_paths = list(
            Path(folder, class_name).glob("*")
        )

        selected_images = random.sample(
            image_paths,
            min(2, len(image_paths))
        )

        image_path = selected_images[0]
        image = Image.open(image_path).convert("RGB")

        axes[row, col * 2].imshow(image)
        axes[row, col * 2].set_title(
            f"{folder} - {class_name}"
        )
        axes[row, col * 2].axis("off")

        image_path = selected_images[-1]
        image = Image.open(image_path).convert("RGB")

        axes[row, col * 2 + 1].imshow(image)
        axes[row, col * 2 + 1].set_title(
            f"{folder} - {class_name}"
        )
        axes[row, col * 2 + 1].axis("off")

plt.tight_layout()
plt.savefig("comparison_training_testing.png", dpi=200)
plt.show()

print("Comparaison terminée.")
