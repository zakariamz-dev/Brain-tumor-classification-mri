
import torch
from torchvision import models

# Charger MobileNetV3-Small avec les poids préentraînés
weights = models.MobileNet_V3_Small_Weights.DEFAULT
model = models.mobilenet_v3_small(weights=weights)

# Compter les paramètres
total_params = sum(p.numel() for p in model.parameters())

print("===== MOBILENETV3-SMALL =====")
print("Modèle chargé avec succès.")
print("Nombre total de paramètres :", total_params)
print("Nombre de classes initiales :", model.classifier[3].out_features)

print("\nArchitecture du classificateur :")
print(model.classifier)
