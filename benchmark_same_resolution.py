
import time
import statistics

import torch
import torch.nn as nn
from torchvision import models

from model import LightweightCNN


# ============================================================
# CONFIGURATION
# ============================================================

WARMUP = 50
REPETITIONS = 300
TRIALS = 5
IMAGE_SIZES = [128, 224]

if not torch.cuda.is_available():
    raise RuntimeError("CUDA is not available. GPU benchmark cannot run.")

DEVICE_CPU = torch.device("cpu")
DEVICE_GPU = torch.device("cuda")

print("GPU available:", torch.cuda.is_available())
print("GPU used:", torch.cuda.get_device_name(0))


# ============================================================
# CHECKPOINT LOADING
# ============================================================

def load_checkpoint(path):
    checkpoint = torch.load(
        path,
        map_location="cpu",
        weights_only=True
    )

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            f"model_state_dict not found in checkpoint: {path}"
        )

    return checkpoint["model_state_dict"]


# LightweightCNN
custom_model = LightweightCNN(num_classes=4)
custom_model.load_state_dict(
    load_checkpoint("best_model.pth")
)

# MobileNetV3-Small
mobilenet = models.mobilenet_v3_small(weights=None)
mobilenet.classifier[3] = nn.Linear(1024, 4)
mobilenet.load_state_dict(
    load_checkpoint("best_mobilenet_frozen.pth")
)

# ResNet18
resnet = models.resnet18(weights=None)
resnet.fc = nn.Linear(512, 4)
resnet.load_state_dict(
    load_checkpoint("best_resnet18.pth")
)


models_dict = {
    "LightweightCNN": custom_model,
    "MobileNetV3-Small": mobilenet,
    "ResNet18": resnet
}


# ============================================================
# BENCHMARK FUNCTION
# ============================================================

def benchmark(model, size, device):

    model = model.to(device)
    model.eval()

    dummy_input = torch.randn(
        1, 3, size, size,
        device=device
    )

    times = []

    with torch.inference_mode():

        # Warm-up
        for _ in range(WARMUP):
            model(dummy_input)

        if device.type == "cuda":
            torch.cuda.synchronize()

        # Repeated measurements
        for _ in range(TRIALS):

            if device.type == "cuda":
                torch.cuda.synchronize()

            start = time.perf_counter()

            for _ in range(REPETITIONS):
                model(dummy_input)

            if device.type == "cuda":
                torch.cuda.synchronize()

            end = time.perf_counter()

            elapsed = end - start
            latency = (elapsed / REPETITIONS) * 1000

            times.append(latency)

    mean_time = statistics.mean(times)
    std_time = statistics.stdev(times) if len(times) > 1 else 0.0
    median_time = statistics.median(times)

    # Release device memory
    model = model.cpu()

    if device.type == "cuda":
        torch.cuda.empty_cache()

    return mean_time, std_time, median_time


# ============================================================
# RUN BENCHMARK
# ============================================================

results = {}

print("\n===== SAME-RESOLUTION MODEL BENCHMARK =====")

for model_name, model in models_dict.items():

    results[model_name] = {}

    for size in IMAGE_SIZES:

        print("\n----------------------------------------")
        print("Model:", model_name)
        print("Input resolution:", f"{size} x {size}")

        cpu_mean, cpu_std, cpu_median = benchmark(
            model, size, DEVICE_CPU
        )

        gpu_mean, gpu_std, gpu_median = benchmark(
            model, size, DEVICE_GPU
        )

        results[model_name][size] = {
            "CPU_mean": cpu_mean,
            "CPU_std": cpu_std,
            "CPU_median": cpu_median,
            "GPU_mean": gpu_mean,
            "GPU_std": gpu_std,
            "GPU_median": gpu_median
        }

        print(
            f"CPU: {cpu_mean:.3f} +/- {cpu_std:.3f} ms/image"
        )
        print(
            f"GPU: {gpu_mean:.3f} +/- {gpu_std:.3f} ms/image"
        )


# ============================================================
# SUMMARY TABLE
# ============================================================

print("\n===== FINAL BENCHMARK RESULTS =====")

print(
    f"{'Model':<22}"
    f"{'Resolution':<14}"
    f"{'CPU (ms)':<20}"
    f"{'GPU (ms)':<20}"
    f"{'GPU (img/s)':<15}"
)

for model_name in models_dict:

    for size in IMAGE_SIZES:

        result = results[model_name][size]

        cpu = result["CPU_mean"]
        gpu = result["GPU_mean"]

        throughput = 1000 / gpu if gpu > 0 else 0

        print(
            f"{model_name:<22}"
            f"{size}x{size:<10}"
            f"{cpu:.3f} +/- {result['CPU_std']:.3f}  "
            f"{gpu:.3f} +/- {result['GPU_std']:.3f}  "
            f"{throughput:.2f}"
        )

print("\nBenchmark completed successfully.")
