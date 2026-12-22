
from model import LightweightCNN

model = LightweightCNN(num_classes=4)

print("Modèle chargé correctement !")
print(model)

print("\nNombre total de paramètres :")
print(sum(p.numel() for p in model.parameters()))
