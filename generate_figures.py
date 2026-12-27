
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, FuncFormatter


# ============================================================
# BRAIN TUMOR CLASSIFICATION
# Scientific Editorial Visualization System
# Palette: Navy / Turquoise / White
# ============================================================

OUTPUT_DIR = Path("assets/figures")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Editorial navy palette
NAVY = "#142B4A"
NAVY_LIGHT = "#294968"
TURQUOISE = "#20A6A6"
TURQUOISE_LIGHT = "#79D0C8"
SLATE = "#718096"
LIGHT_BG = "#F4F7FA"
GRID = "#E3EAF0"
WHITE = "#FFFFFF"
DARK = "#182B3A"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 10,
    "axes.titlesize": 15,
    "axes.titleweight": "bold",
    "axes.labelsize": 10,
    "axes.labelcolor": NAVY,
    "text.color": DARK,
    "xtick.color": SLATE,
    "ytick.color": NAVY,
    "figure.facecolor": WHITE,
    "axes.facecolor": WHITE,
    "savefig.facecolor": WHITE,
    "axes.edgecolor": GRID,
    "axes.linewidth": 0.8,
    "axes.grid": True,
    "grid.color": GRID,
    "grid.linewidth": 0.8,
    "grid.alpha": 0.8,
})


def editorial_header(fig, section, title, subtitle):
    fig.text(
        0.08, 0.94, section.upper(),
        fontsize=9, fontweight="bold",
        color=TURQUOISE
    )
    fig.text(
        0.08, 0.885, title,
        fontsize=19, fontweight="bold",
        color=NAVY
    )
    fig.text(
        0.08, 0.84, subtitle,
        fontsize=9, color=SLATE
    )


def save_figure(fig, filename):
    fig.savefig(
        OUTPUT_DIR / filename,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0.25
    )
    plt.close(fig)
    print(f"[SAVED] {OUTPUT_DIR / filename}")


def clean_axis(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.set_axisbelow(True)


# ============================================================
# FIGURE 1 — DATASET DISTRIBUTION
# ============================================================

def figure_dataset_distribution():

    classes = [
        "Glioma",
        "Meningioma",
        "No tumor",
        "Pituitary"
    ]

    training = np.array([826, 822, 395, 827])
    testing = np.array([100, 115, 105, 74])

    x = np.arange(len(classes))
    width = 0.34

    fig, ax = plt.subplots(figsize=(11, 6))

    editorial_header(
        fig,
        "Figure 01 | Dataset",
        "MRI Dataset Distribution",
        "Original training and testing partitions across four diagnostic classes"
    )

    bars1 = ax.bar(
        x - width / 2,
        training,
        width,
        color=NAVY,
        label="Training",
        zorder=3
    )

    bars2 = ax.bar(
        x + width / 2,
        testing,
        width,
        color=TURQUOISE,
        label="Testing",
        zorder=3
    )

    for bars in (bars1, bars2):
        for bar in bars:
            height = bar.get_height()
            ax.annotate(
                f"{int(height)}",
                (bar.get_x() + bar.get_width() / 2, height),
                xytext=(0, 5),
                textcoords="offset points",
                ha="center",
                fontsize=9,
                fontweight="bold",
                color=NAVY
            )

    ax.set_xticks(x)
    ax.set_xticklabels(classes, fontweight="medium")
    ax.set_ylabel("Number of MRI images")
    ax.set_ylim(0, 1000)
    ax.set_yticks(np.arange(0, 1001, 200))
    ax.grid(axis="y")
    ax.grid(axis="x", visible=False)
    ax.legend(
        frameon=False,
        loc="upper right",
        ncol=2
    )

    clean_axis(ax)

    fig.text(
        0.08, 0.035,
        "Total dataset: 3,264 images | Training: 2,870 | Testing: 394",
        fontsize=9,
        color=SLATE
    )

    fig.subplots_adjust(
        top=0.76,
        bottom=0.17,
        left=0.10,
        right=0.96
    )

    save_figure(fig, "01_dataset_distribution.png")


# ============================================================
# FIGURE 2 — CLASSIFICATION PERFORMANCE
# ============================================================

def figure_classification_performance():

    models = [
        "LightweightCNN",
        "MobileNetV3-Small",
        "ResNet18"
    ]

    accuracy = np.array([45.94, 76.40, 58.38])
    balanced = np.array([47.62, 75.69, 57.67])
    macro_f1 = np.array([43.91, 74.14, 54.98])

    metrics = [
        ("Accuracy", accuracy, NAVY),
        ("Balanced Accuracy", balanced, TURQUOISE),
        ("Macro F1-score", macro_f1, SLATE)
    ]

    y = np.arange(len(models))
    height = 0.22

    fig, ax = plt.subplots(figsize=(11, 6.5))

    editorial_header(
        fig,
        "Figure 02 | Classification",
        "Classification Performance",
        "Comparative evaluation on the supplied testing partition"
    )

    for i, (label, values, color) in enumerate(metrics):

        bars = ax.barh(
            y + (i - 1) * height,
            values,
            height,
            color=color,
            label=label,
            zorder=3
        )

        for bar, value in zip(bars, values):
            ax.text(
                value + 1,
                bar.get_y() + bar.get_height() / 2,
                f"{value:.2f}%",
                va="center",
                fontsize=8.5,
                fontweight="bold",
                color=NAVY
            )

    ax.set_yticks(y)
    ax.set_yticklabels(models, fontweight="medium")
    ax.invert_yaxis()
    ax.set_xlim(0, 95)
    ax.set_xlabel("Performance (%)")
    ax.xaxis.set_major_formatter(
        PercentFormatter(xmax=100)
    )
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)

    ax.legend(
        frameon=False,
        loc="lower right",
        ncol=1
    )

    clean_axis(ax)

    fig.text(
        0.08, 0.035,
        "Higher values indicate better classification performance.",
        fontsize=9,
        color=SLATE
    )

    fig.subplots_adjust(
        top=0.76,
        bottom=0.16,
        left=0.22,
        right=0.94
    )

    save_figure(fig, "02_classification_performance.png")


# ============================================================
# FIGURE 3 — MODEL COMPLEXITY
# ============================================================

def figure_model_complexity():

    models = [
        "LightweightCNN",
        "MobileNetV3-Small",
        "ResNet18"
    ]

    parameters = [
        93988,
        1521956,
        11178564
    ]

    fig, ax = plt.subplots(figsize=(10.5, 5.5))

    editorial_header(
        fig,
        "Figure 03 | Architecture",
        "Model Parameter Complexity",
        "Number of trainable parameters across the evaluated architectures"
    )

    colors = [TURQUOISE, NAVY_LIGHT, NAVY]

    bars = ax.barh(
        models,
        parameters,
        color=colors,
        height=0.52,
        zorder=3
    )

    for bar, value in zip(bars, parameters):
        ax.text(
            value * 1.12,
            bar.get_y() + bar.get_height() / 2,
            f"{value:,}",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=NAVY
        )

    ax.set_xscale("log")
    ax.set_xlabel("Number of parameters (logarithmic scale)")
    ax.set_xlim(50000, 40000000)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)

    ax.invert_yaxis()
    clean_axis(ax)

    fig.text(
        0.08, 0.035,
        "The logarithmic scale highlights differences across model sizes.",
        fontsize=9,
        color=SLATE
    )

    fig.subplots_adjust(
        top=0.75,
        bottom=0.17,
        left=0.23,
        right=0.93
    )

    save_figure(fig, "03_model_complexity.png")


# ============================================================
# FIGURE 4 — CHECKPOINT SIZE
# ============================================================

def figure_checkpoint_size():

    models = [
        "LightweightCNN",
        "MobileNetV3-Small",
        "ResNet18"
    ]

    sizes = [0.37, 5.94, 42.72]

    fig, ax = plt.subplots(figsize=(10.5, 5.5))

    editorial_header(
        fig,
        "Figure 04 | Storage",
        "Model Checkpoint Footprint",
        "Serialized checkpoint size for each evaluated architecture"
    )

    colors = [TURQUOISE, NAVY_LIGHT, NAVY]

    bars = ax.barh(
        models,
        sizes,
        color=colors,
        height=0.52,
        zorder=3
    )

    for bar, value in zip(bars, sizes):
        ax.text(
            value + 0.8,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.2f} MB",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=NAVY
        )

    ax.set_xlabel("Checkpoint size (MB)")
    ax.set_xlim(0, 52)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)

    ax.invert_yaxis()
    clean_axis(ax)

    fig.text(
        0.08, 0.035,
        "Smaller checkpoint files require less storage.",
        fontsize=9,
        color=SLATE
    )

    fig.subplots_adjust(
        top=0.75,
        bottom=0.17,
        left=0.23,
        right=0.93
    )

    save_figure(fig, "04_checkpoint_size.png")


# ============================================================
# FIGURE 5 — INFERENCE LATENCY
# ============================================================

def figure_inference_latency():

    models = [
        "LightweightCNN",
        "MobileNetV3-Small"
    ]

    latency = [0.5343, 5.079]

    fig, ax = plt.subplots(figsize=(10.5, 5.5))

    editorial_header(
        fig,
        "Figure 05 | Efficiency",
        "GPU Inference Latency",
        "Reported mean latency at a common input resolution of 128 × 128"
    )

    colors = [TURQUOISE, NAVY]

    bars = ax.barh(
        models,
        latency,
        color=colors,
        height=0.48,
        zorder=3
    )

    for bar, value in zip(bars, latency):
        ax.text(
            value + 0.10,
            bar.get_y() + bar.get_height() / 2,
            f"{value:.4f} ms",
            va="center",
            fontsize=10,
            fontweight="bold",
            color=NAVY
        )

    ax.set_xlabel("Mean GPU latency (milliseconds per image)")
    ax.set_xlim(0, 6.2)
    ax.grid(axis="x")
    ax.grid(axis="y", visible=False)

    ax.invert_yaxis()
    clean_axis(ax)

    fig.text(
        0.08, 0.035,
        "Only models with reported measurements at 128 × 128 are included.",
        fontsize=9,
        color=SLATE
    )

    fig.subplots_adjust(
        top=0.75,
        bottom=0.17,
        left=0.23,
        right=0.93
    )

    save_figure(fig, "05_inference_latency.png")


# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":

    print("\n" + "=" * 60)
    print("SCIENTIFIC EDITORIAL FIGURE GENERATION")
    print("=" * 60)

    figure_dataset_distribution()
    figure_classification_performance()
    figure_model_complexity()
    figure_checkpoint_size()
    figure_inference_latency()

    print("\nAll five figures generated successfully.")
    print(f"Output directory: {OUTPUT_DIR.resolve()}")
