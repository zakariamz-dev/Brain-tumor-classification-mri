
import torch
import torch.nn as nn
import statistics
import time

from torchvision import models
from model import LightweightCNN

device = torch.device("cuda")

WARMUP = 100
REPETITIONS = 500
TRIALS = 7

print("GPU :", torch.cuda.get_device_name(0))

# Charger LightweightCNN
cnn = LightweightCNN(num_classes=4)

checkpoint_cnn = torch.load(
    "best_model.pth",
    map_location="cpu",
    weights_only=True
)

cnn.load_state_dict(checkpoint_cnn["model_state_dict"])

# Charger MobileNetV3-Small
mobile = models.mobilenet_v3_small(weights=None)
mobile.classifier[3] = nn.Linear(1024, 4)

checkpoint_mobile = torch.load(
    "best_mobilenet_frozen.pth",
    map_location="cpu",
    weights_only=True
)

mobile.load_state_dict(checkpoint_mobile["model_state_dict"])

models_dict = {
    "LightweightCNN": cnn,
    "MobileNetV3-Small": mobile
}

def benchmark(model, size):

    model = model.to(device)
    model.eval()

    x = torch.randn(1, 3, size, size, device=device)

    results = []

    with torch.inference_mode():

        # Warm-up
        for _ in range(WARMUP):
            model(x)

        torch.cuda.synchronize()

        # Mesures
        for _ in range(TRIALS):

            torch.cuda.synchronize()
            start = time.perf_counter()

            for _ in range(REPETITIONS):
                model(x)

            torch.cuda.synchronize()
            end = time.perf_counter()

            elapsed = (end - start) * 1000
            results.append(elapsed / REPETITIONS)

    model = model.cpu()
    torch.cuda.empty_cache()

    return statistics.mean(results), statistics.stdev(results)


print("\n===== BENCHMARK GPU LATENCE =====")

for name, model in models_dict.items():

    for size in [128, 224]:

        mean, std = benchmark(model, size)

        print(
            f"{name} | {size}x{size} | "
            f"Moyenne : {mean:.4f} ms | "
            f"Ecart-type : {std:.4f} ms"
        )

print("\nBenchmark terminé.")
