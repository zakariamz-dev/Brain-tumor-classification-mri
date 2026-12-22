
import torch
import torch.nn as nn
from torchvision import models

# Charger MobileNetV3-Small préentraîné
weights = models.MobileNet_V3_Small_Weights.DEFAULT
model = models.mobilenet_v3_small(weights=weights)

# Remplacer le classificateur final (1000 classes -> 4 classes)
model.classifier[3] = nn.Linear(
    in_features=1024,
    out_features=4
)

# Compter les paramètres
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(
    p.numel() for p in model.parameters()
    if p.requires_grad
)

print("===== MOBILENETV3-SMALL ADAPTÉ =====")
print("Nombre de classes :", model.classifier[3].out_features)
print("Nombre total de paramètres :", total_params)
print("Paramètres entraînables :", trainable_params)
print("\nClassificateur modifié :")
print(model.classifier)

# Vérifier le passage d'une image dans le modèle
x = torch.randn(1, 3, 128, 128)
output = model(x)

print("\nDimensions de sortie :", output.shape)
