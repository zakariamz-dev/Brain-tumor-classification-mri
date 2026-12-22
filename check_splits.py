
from collections import Counter
from torchvision import datasets

train_dataset = datasets.ImageFolder("Training")
test_dataset = datasets.ImageFolder("Testing")

print("Classes :", train_dataset.classes)

print("\n===== TRAINING =====")
for name, count in zip(
    train_dataset.classes,
    Counter(train_dataset.targets).values()
):
    print(name, ":", count)

print("\n===== TESTING =====")
for name, count in zip(
    test_dataset.classes,
    Counter(test_dataset.targets).values()
):
    print(name, ":", count)
