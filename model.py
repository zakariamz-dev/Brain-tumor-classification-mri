
import torch
import torch.nn as nn


class LightweightCNN(nn.Module):

    def __init__(self, num_classes=4):
        super(LightweightCNN, self).__init__()

        # Convolutional block 1
        self.block1 = nn.Sequential(
            nn.Conv2d(
                3, 32,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        # Convolutional block 2
        self.block2 = nn.Sequential(
            nn.Conv2d(
                32, 64,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        # Convolutional block 3
        self.block3 = nn.Sequential(
            nn.Conv2d(
                64, 128,
                kernel_size=3,
                padding=1,
                bias=False
            ),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2)
        )

        # Global Average Pooling
        self.global_pool = nn.AdaptiveAvgPool2d(1)

        # Classification head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):

        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)

        x = self.global_pool(x)
        x = self.classifier(x)

        return x


if __name__ == "__main__":

    model = LightweightCNN(num_classes=4)

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    trainable_params = sum(
        p.numel() for p in model.parameters()
        if p.requires_grad
    )

    print(model)
    print("\nNombre de classes :", 4)
    print("Total paramètres :", total_params)
    print("Paramètres entraînables :", trainable_params)
