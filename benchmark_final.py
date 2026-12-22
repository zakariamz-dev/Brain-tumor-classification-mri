
import torch
import torch.nn as nn
import time
import statistics

from torchvision import models
from model import LightweightCNN

# ==========================================
# CONFIGURATION
# ==========================================

device = torch.device("cuda")

WARMUP = 100
REPETITIONS = 300
TRIALS = 7

torch.backends.cudnn.benchmark = False

print("GPU :", torch.cuda.get_device_name(0))

# ==========================================
# CHARGEMENT DES TROIS MODÈLES
# ==========================================

# 1. LightweightCNN
cnn = LightweightCNN(num_classes=4)

checkpoint = torch.load(
    "best_model.pth",
    map_location="cpu",
    weights_only=True
)

cnn.load_state_dict(checkpoint["model_state_dict"])

# 2. MobileNetV3-Small
mobile = models.mobilenet_v3_small(weights=None)
mobile.classifier[3] = nn.Linear(1024, 4)

checkpoint = torch.load(
    "best_mobilenet_frozen.pth",
    map_location="cpu",
    weights_only=True
)

mobile.load_state_dict(checkpoint["model_state_dict"])

# 3. ResNet18
resnet = models.resnet18(weights=None)
resnet.fc = nn.Linear(512, 4)

checkpoint = torch.load(
    "best_resnet18.pth",
    map_location="cpu",
    weights_only=True
)

resnet.load_state_dict(checkpoint["model_state_dict"])

models_dict = {
    "LightweightCNN": cnn,
    "MobileNetV3-Small": mobile,
    "ResNet18": resnet
}

# ==========================================
# FONCTION DE BENCHMARK
# ==========================================

def benchmark(model, size):

    model = model.to(device)
    model.eval()

    x = torch.randn(
        1, 3, size, size,
        device=device
    )

    results = []

    with torch.inference_mode():

        # Warm-up
        for _ in range(WARMUP):
            model(x)

        torch.cuda.synchronize()

        # Mesures répétées
        for trial in range(TRIALS):

            torch.cuda.synchronize()

            start = time.perf_counter()

            for _ in range(REPETITIONS):
                model(x)

            torch.cuda.synchronize()

            end = time.perf_counter()

            elapsed_ms = (end - start) * 1000

            latency = elapsed_ms / REPETITIONS

            results.append(latency)

    mean = statistics.mean(results)
    std = statistics.stdev(results)

    model = model.cpu()
    torch.cuda.empty_cache()

    return mean, std

# ==========================================
# EXÉCUTION
# ==========================================

print("\n===== BENCHMARK FINAL GPU =====")
print("Batch size : 1")
print("Warm-up :", WARMUP)
print("Répétitions par essai :", REPETITIONS)
print("Nombre d'essais :", TRIALS)

for name, model in models_dict.items():

    for size in [128, 224]:

        mean, std = benchmark(model, size)

        print(
            f"{name} | {size}x{size} | "
            f"Moyenne : {mean:.4f} ms | "
            f"Ecart-type : {std:.4f} ms"
        )

print("\n===== BENCHMARK TERMINÉ =====")
