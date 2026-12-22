
import torch
import time

print("GPU :", torch.cuda.get_device_name(0))

x = torch.randn(1, 3, 224, 224, device="cuda")

# Warm-up
for _ in range(100):
    y = torch.matmul(
        torch.randn(512, 512, device="cuda"),
        torch.randn(512, 512, device="cuda")
    )

torch.cuda.synchronize()

times = []

for _ in range(10):

    start = time.perf_counter()

    for _ in range(100):
        a = torch.randn(512, 512, device="cuda")
        b = torch.randn(512, 512, device="cuda")
        c = torch.matmul(a, b)

    torch.cuda.synchronize()

    end = time.perf_counter()

    times.append((end - start) * 1000 / 100)

print("\n===== TEST GPU =====")

for i, t in enumerate(times):
    print(f"Essai {i+1}: {t:.3f} ms")

print("\nMoyenne :", sum(times) / len(times), "ms")
