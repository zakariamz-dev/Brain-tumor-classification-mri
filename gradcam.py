
import csv
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

from PIL import Image
from torchvision import transforms
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from model import LightweightCNN


# ============================================================
# 1. EXPERIMENTAL CONFIGURATION
# ============================================================

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

IMAGE_SIZE = 128
RANDOM_SEED = 42

MODEL_PATH = Path("best_model.pth")
TEST_DIR = Path("Testing")
OUTPUT_DIR = Path("gradcam_results")

OUTPUT_FIGURE = OUTPUT_DIR / "GradCAM_Professional_300dpi.png"
OUTPUT_PDF = OUTPUT_DIR / "GradCAM_Professional.pdf"
OUTPUT_CSV = OUTPUT_DIR / "gradcam_summary.csv"

CLASS_NAMES = [
    "glioma_tumor",
    "meningioma_tumor",
    "no_tumor",
    "pituitary_tumor"
]

CLASS_LABELS = {
    "glioma_tumor": "Glioma",
    "meningioma_tumor": "Meningioma",
    "no_tumor": "No Tumor",
    "pituitary_tumor": "Pituitary Tumor"
}

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp"}

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

TRANSFORM = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor()
])


# ============================================================
# 2. REPRODUCIBILITY
# ============================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(RANDOM_SEED)


# ============================================================
# 3. SCIENTIFIC FIGURE CONFIGURATION
# ============================================================

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "bold",
    "figure.titlesize": 17,
    "figure.titleweight": "bold",
    "savefig.dpi": 300,
    "figure.facecolor": "white",
    "axes.facecolor": "white"
})


# ============================================================
# 4. GRAD-CAM IMPLEMENTATION
# ============================================================

class GradCAM:

    def __init__(self, model, target_layer):

        self.model = model
        self.activations = None
        self.gradients = None

        self.forward_handle = target_layer.register_forward_hook(
            self._forward_hook
        )

    def _forward_hook(self, module, inputs, output):

        self.activations = output

        if output.requires_grad:
            output.register_hook(self._gradient_hook)

    def _gradient_hook(self, gradient):

        self.gradients = gradient

    def generate(self, input_tensor, original_size):

        self.model.zero_grad(set_to_none=True)

        self.activations = None
        self.gradients = None

        logits = self.model(input_tensor)

        probabilities = torch.softmax(logits, dim=1)

        predicted_index = int(
            torch.argmax(probabilities, dim=1).item()
        )

        confidence = float(
            probabilities[0, predicted_index].item()
        )

        # Backpropagation from the predicted class score
        score = logits[0, predicted_index]
        score.backward()

        if self.activations is None or self.gradients is None:
            raise RuntimeError(
                "Unable to retrieve Grad-CAM activations or gradients."
            )

        # Global average pooling of gradients
        weights = torch.mean(
            self.gradients,
            dim=(2, 3),
            keepdim=True
        )

        # Weighted combination of feature maps
        cam = torch.sum(
            weights * self.activations,
            dim=1,
            keepdim=True
        )

        # Retain positive contributions
        cam = F.relu(cam)

        # Resize CAM to original image dimensions
        cam = F.interpolate(
            cam,
            size=(original_size[1], original_size[0]),
            mode="bilinear",
            align_corners=False
        )

        cam = cam.squeeze().detach().cpu().numpy()

        # Normalize activation map
        cam_min = cam.min()
        cam_max = cam.max()

        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        return cam, predicted_index, confidence

    def close(self):

        self.forward_handle.remove()


# ============================================================
# 5. MODEL LOADING
# ============================================================

def load_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"Checkpoint not found: {MODEL_PATH}"
        )

    model = LightweightCNN(num_classes=len(CLASS_NAMES))

    checkpoint = torch.load(
        MODEL_PATH,
        map_location=DEVICE,
        weights_only=True
    )

    if isinstance(checkpoint, dict) and "model_state_dict" in checkpoint:
        state_dict = checkpoint["model_state_dict"]

    elif isinstance(checkpoint, dict) and "state_dict" in checkpoint:
        state_dict = checkpoint["state_dict"]

    else:
        state_dict = checkpoint

    model.load_state_dict(state_dict)

    model.to(DEVICE)
    model.eval()

    total_parameters = sum(
        parameter.numel() for parameter in model.parameters()
    )

    print("\nMODEL LOADED SUCCESSFULLY")
    print("----------------------------------------")
    print(f"Checkpoint       : {MODEL_PATH}")
    print(f"Device           : {DEVICE}")
    print(f"Number of classes: {len(CLASS_NAMES)}")
    print(f"Parameters       : {total_parameters:,}")
    print("----------------------------------------")

    return model


# ============================================================
# 6. IMAGE PROCESSING
# ============================================================

def process_image(model, gradcam, image_path, true_class):

    with Image.open(image_path) as image:
        original = image.convert("RGB")

    input_tensor = TRANSFORM(original).unsqueeze(0).to(DEVICE)

    original_size = original.size

    cam, predicted_index, confidence = gradcam.generate(
        input_tensor,
        original_size
    )

    predicted_class = CLASS_NAMES[predicted_index]

    result = {
        "image": image_path.name,
        "true_class": true_class,
        "predicted_class": predicted_class,
        "confidence_percent": round(confidence * 100, 2),
        "correct": predicted_class == true_class,
        "original": np.asarray(original),
        "cam": cam
    }

    return result


# ============================================================
# 7. PROFESSIONAL SCIENTIFIC FIGURE
# ============================================================

def create_professional_figure(results):

    if len(results) != 4:
        raise ValueError(
            "Exactly one image per class is required."
        )

    fig = plt.figure(figsize=(13, 17))

    grid = fig.add_gridspec(
        nrows=4,
        ncols=3,
        width_ratios=[1, 1, 0.045],
        left=0.075,
        right=0.92,
        top=0.88,
        bottom=0.105,
        hspace=0.43,
        wspace=0.16
    )

    fig.suptitle(
        "GRAD-CAM VISUAL EXPLANATION",
        fontsize=19,
        fontweight="bold",
        y=0.965
    )

    fig.text(
        0.5,
        0.935,
        "Lightweight CNN for Brain Tumor MRI Classification",
        ha="center",
        fontsize=11
    )

    fig.text(
        0.5,
        0.908,
        "Original MRI images and class-discriminative activation maps",
        ha="center",
        fontsize=9,
        color="dimgray"
    )

    for row_index, result in enumerate(results):

        original_ax = fig.add_subplot(grid[row_index, 0])
        cam_ax = fig.add_subplot(grid[row_index, 1])

        true_label = CLASS_LABELS[result["true_class"]]
        predicted_label = CLASS_LABELS[result["predicted_class"]]

        # --------------------------------------------
        # ORIGINAL MRI
        # --------------------------------------------

        original_ax.imshow(result["original"])

        original_ax.set_title(
            f"(a) Original MRI | Ground truth: {true_label}",
            pad=9
        )

        original_ax.set_axis_off()

        # --------------------------------------------
        # GRAD-CAM OVERLAY
        # --------------------------------------------

        cam_ax.imshow(result["original"])

        cam_ax.imshow(
            result["cam"],
            cmap="jet",
            alpha=0.45,
            vmin=0,
            vmax=1
        )

        cam_ax.set_title(
            f"(b) Grad-CAM | Prediction: {predicted_label}",
            pad=9
        )

        cam_ax.set_axis_off()

        # --------------------------------------------
        # CLASSIFICATION INFORMATION
        # --------------------------------------------

        status = (
            "Correct classification"
            if result["correct"]
            else "Incorrect classification"
        )

        information = (
            f"Confidence: {result['confidence_percent']:.2f}%"
            f" | {status}"
        )

        cam_ax.text(
            0.5,
            -0.075,
            information,
            transform=cam_ax.transAxes,
            ha="center",
            va="top",
            fontsize=8,
            color="black"
        )

        # Horizontal separator
        if row_index < 3:

            original_ax.plot(
                [0, 1],
                [-0.13, -0.13],
                transform=original_ax.transAxes,
                color="lightgray",
                linewidth=0.8,
                clip_on=False
            )

            cam_ax.plot(
                [0, 1],
                [-0.13, -0.13],
                transform=cam_ax.transAxes,
                color="lightgray",
                linewidth=0.8,
                clip_on=False
            )

    # --------------------------------------------
    # COMMON ACTIVATION COLOR SCALE
    # --------------------------------------------

    color_axis = fig.add_subplot(grid[:, 2])

    scalar_map = ScalarMappable(
        norm=Normalize(vmin=0, vmax=1),
        cmap="jet"
    )

    scalar_map.set_array([])

    colorbar = fig.colorbar(
        scalar_map,
        cax=color_axis
    )

    colorbar.set_label(
        "Relative Grad-CAM activation",
        fontsize=9,
        labelpad=12
    )

    colorbar.set_ticks([0, 0.25, 0.50, 0.75, 1.0])

    # --------------------------------------------
    # SCIENTIFIC LIMITATION NOTE
    # --------------------------------------------

    fig.text(
        0.075,
        0.045,
        "Note: The images are illustrative examples selected from "
        "the test set using a fixed random seed. Grad-CAM highlights "
        "regions contributing to the model prediction and does not "
        "provide clinically validated tumor localization or diagnosis.",
        ha="left",
        fontsize=8,
        color="dimgray",
        wrap=True
    )

    fig.text(
        0.92,
        0.022,
        "Resolution: 300 DPI",
        ha="right",
        fontsize=8,
        color="dimgray"
    )

    # Save PNG
    fig.savefig(
        OUTPUT_FIGURE,
        dpi=300,
        bbox_inches="tight",
        facecolor="white"
    )

    # Save PDF
    fig.savefig(
        OUTPUT_PDF,
        bbox_inches="tight",
        facecolor="white"
    )

    plt.close(fig)

    print("\nSCIENTIFIC FIGURES SAVED")
    print("----------------------------------------")
    print(f"PNG : {OUTPUT_FIGURE.resolve()}")
    print(f"PDF : {OUTPUT_PDF.resolve()}")
    print("Resolution: 300 DPI")
    print("Layout: 4 rows x 2 columns")
    print("----------------------------------------")


# ============================================================
# 8. CSV SUMMARY
# ============================================================

def save_summary(results):

    fieldnames = [
        "image",
        "true_class",
        "predicted_class",
        "confidence_percent",
        "correct"
    ]

    with open(
        OUTPUT_CSV,
        mode="w",
        newline="",
        encoding="utf-8-sig"
    ) as csv_file:

        writer = csv.DictWriter(
            csv_file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for result in results:

            writer.writerow({
                key: result[key]
                for key in fieldnames
            })

    print(f"\nCSV summary saved: {OUTPUT_CSV.resolve()}")


# ============================================================
# 9. MAIN EXECUTION
# ============================================================

def main():

    print("\n========================================")
    print(" PROFESSIONAL GRAD-CAM ANALYSIS")
    print("========================================")

    model = load_model()

    # Last convolutional layer of LightweightCNN
    target_layer = model.block3[0]

    gradcam = GradCAM(
        model=model,
        target_layer=target_layer
    )

    results = []

    # Independent reproducible random generator
    rng = random.Random(RANDOM_SEED)

    try:

        for class_name in CLASS_NAMES:

            class_directory = TEST_DIR / class_name

            if not class_directory.exists():
                raise FileNotFoundError(
                    f"Class directory not found: {class_directory}"
                )

            image_files = sorted([
                path
                for path in class_directory.iterdir()
                if path.suffix.lower() in IMAGE_EXTENSIONS
            ])

            if not image_files:
                raise RuntimeError(
                    f"No images found in: {class_directory}"
                )

            # Reproducible random selection
            selected_image = rng.choice(image_files)

            print("\n----------------------------------------")
            print(f"Class: {CLASS_LABELS[class_name]}")
            print(f"Selected image: {selected_image.name}")

            result = process_image(
                model,
                gradcam,
                selected_image,
                class_name
            )

            results.append(result)

            print(
                f"Prediction: "
                f"{CLASS_LABELS[result['predicted_class']]}"
            )

            print(
                f"Confidence: "
                f"{result['confidence_percent']:.2f}%"
            )

            print(
                "Correct classification: "
                f"{'Yes' if result['correct'] else 'No'}"
            )

        create_professional_figure(results)

        save_summary(results)

        correct_count = sum(
            result["correct"] for result in results
        )

        print("\n========================================")
        print(" GRAD-CAM ANALYSIS COMPLETED")
        print("========================================")

        print(f"Images processed: {len(results)}")
        print(f"Correct predictions: {correct_count}")
        print(f"Incorrect predictions: {len(results) - correct_count}")

        print(
            "Accuracy on selected illustrative images: "
            f"{100 * correct_count / len(results):.2f}%"
        )

        print(f"Random seed: {RANDOM_SEED}")
        print(f"Output directory: {OUTPUT_DIR.resolve()}")

        print("========================================")

    finally:

        gradcam.close()


if __name__ == "__main__":
    main()
