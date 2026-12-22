
import torch
import torch.nn as nn
import statistics

from torchvision import models
from model import LightweightCNN

WARMUP = 50
REPETITIONS = 300
TRIALS = 5

device = torch.device("cuda")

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

def precise_benchmark(model, size):

    model = model.to(device)
    model.eval()

    x = torch.randn(1, 3, size, size, device=device)

    with torch.inference_mode():

        for _ in range(WARMUP):
            model(x)

        torch.cuda.synchronize()

        results = []

        for trial in range(TRIALS):

            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)

            start_event.record()

            for _ in range(REPETITIONS):
                model(x)

            end_event.record()
            torch.cuda.synchronize()

            elapsed = start_event.elapsed_time(end_event)

            results.append(elapsed / REPETITIONS)

    model = model.cpu()
    torch.cuda.empty_cache()

    return statistics.mean(results), statistics.stdev(results)

print("\n===== BENCHMARK GPU PRÉCIS =====")

for name, model in models_dict.items():

    for size in [128, 224]:

        mean, std = precise_benchmark(model, size)

        print(
            f"{name} | {size}x{size} | "
            f"Moyenne : {mean:.4f} ms | "
            f"Écart-type : {std:.4f} ms"
        )

print("\nBenchmark terminé.")
