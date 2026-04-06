"""
MiDaS v2 / DPT-Hybrid wrapper (torch.hub).

MiDaS uses its own preprocessing pipeline (not ImageNet stats),
so a separate transform is applied via preprocess().
Output is inverse depth (disparity) — normalized per-map during visualization.
"""
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image


class MiDaSModel(nn.Module):
    """
    model_type : 'MiDaS'      → v2, ResNeXt-101  (2020)
                 'DPT_Large'  → DPT, ViT-L        (2021)
    """

    _TRANSFORM_MAP = {
        'MiDaS':      'default_transform',
        'DPT_Hybrid': 'dpt_transform',
        'DPT_Large':  'dpt_transform',
    }

    def __init__(self, model_type: str = 'DPT_Large', pretrained: bool = True):
        super().__init__()
        self.model_type = model_type
        self.net = torch.hub.load(
            'intel-isl/MiDaS', model_type, pretrained=pretrained, trust_repo=True
        )
        midas_tf = torch.hub.load(
            'intel-isl/MiDaS', 'transforms', trust_repo=True
        )
        self.transform = getattr(midas_tf, self._TRANSFORM_MAP[model_type])

    def preprocess(self, pil_img: Image.Image) -> torch.Tensor:
        """PIL Image → (1, 3, H, W) tensor (MiDaS 전용 정규화 적용)."""
        img_np = np.array(pil_img.convert('RGB'))
        return self.transform(img_np)   # (1, 3, H, W)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        x : (1, 3, H, W) — MiDaS 전용 transform 이 적용된 텐서
        returns : (1, 1, H, W) inverse depth
        """
        pred = self.net(x)              # (1, H', W') or (H', W')
        if pred.dim() == 2:
            pred = pred.unsqueeze(0).unsqueeze(0)
        elif pred.dim() == 3:
            pred = pred.unsqueeze(1)
        return pred
