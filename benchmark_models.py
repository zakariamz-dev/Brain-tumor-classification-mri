
import torch
import torch.nn as nn
import time

from torchvision import models
from model import LightweightCNN

# Configuration
device_gpu = torch.device("cuda")
device_cpu = torch.device("cpu")

# Charger les modèles
custom_model = LightweightCNN(num_classes=4)

checkpoint_custom = torch.load(
    "best_model.pth",
    map_location="cpu",
    weights_only=True
)

custom_model.load_state_dict(
    checkpoint_custom["model_state_dict"]
)

weights = models.MobileNet_V3_Small_Weights.DEFAULT

mobilenet = models.mobilenet_v3_small(weights=None)
mobilenet.classifier[3] = nn.Linear(1024, 4)

checkpoint_mobile = torch.load(
    "best_mobilenet_frozen.pth",
    map_location="cpu",
    weights_only=True
)

mobilenet.load_state_dict(
    checkpoint_mobile["model_state_dict"]
)

models_dict = {
    "LightweightCNN": (custom_model, 128),
    "MobileNetV3-Small": (mobilenet, 224)
}

def benchmark(model, size, device):

    model = model.to(device)
    model.eval()

    dummy_input = torch.randn(1, 3, size, size).to(device)

    # Échauffement
    with torch.no_grad():
        for _ in range(20):
            model(dummy_input)

    if device.type == "cuda":
        torch.cuda.synchronize()

    # Mesure
    repetitions = 200

    start = time.perf_counter()

    with torch.no_grad():
        for _ in range(repetitions):
            model(dummy_input)

    if device.type == "cuda":
        torch.cuda.synchronize()

    elapsed = time.perf_counter() - start

    model = model.cpu()

    return (elapsed / repetitions) * 1000


print("\n===== COMPARAISON DES TEMPS D'INFÉRENCE =====")

for name, (model, size) in models_dict.items():

    print("\nModèle :", name)
    print("Entrée :", size, "x", size)

    cpu_time = benchmark(model, size, device_cpu)

    gpu_time = benchmark(model, size, device_gpu)

    print("CPU :", f"{cpu_time:.3f} ms/image")
    print("GPU :", f"{gpu_time:.3f} ms/image")

print("\nBenchmark terminé.")
