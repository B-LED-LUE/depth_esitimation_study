"""
ResNet-50 backbone.

Extracts 4-scale feature maps from torchvision ResNet-50.

Output shapes (for 384x384 input):
    f1: (B, 256,  96, 96)  — stride 4  (layer1)
    f2: (B, 512,  48, 48)  — stride 8  (layer2)
    f3: (B, 1024, 24, 24)  — stride 16 (layer3)
    f4: (B, 2048, 12, 12)  — stride 32 (layer4)
"""
import torch
import torch.nn as nn
from torchvision import models
from typing import List


class ResNetBackbone(nn.Module):
    def __init__(self, pretrained: bool = True):
        super().__init__()
        weights = models.ResNet50_Weights.IMAGENET1K_V1 if pretrained else None
        resnet = models.resnet50(weights=weights)

        # stem: conv1(7x7, stride2) -> bn -> relu -> maxpool(stride2) = stride 4 total
        self.stem = nn.Sequential(
            resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool
        )
        self.layer1 = resnet.layer1  # stride 4  -> 256ch
        self.layer2 = resnet.layer2  # stride 8  -> 512ch
        self.layer3 = resnet.layer3  # stride 16 -> 1024ch
        self.layer4 = resnet.layer4  # stride 32 -> 2048ch

        self.out_channels = [256, 512, 1024, 2048]

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        x = self.stem(x)
        f1 = self.layer1(x)    # (B, 256,  H/4,  W/4)
        f2 = self.layer2(f1)   # (B, 512,  H/8,  W/8)
        f3 = self.layer3(f2)   # (B, 1024, H/16, W/16)
        f4 = self.layer4(f3)   # (B, 2048, H/32, W/32)
        return [f1, f2, f3, f4]
