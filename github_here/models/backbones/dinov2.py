"""
DINOv2-B (ViT-B/14) backbone (via torch.hub).

Same hook-based extraction as ViTBackbone but with patch_size=14.
Input must be a multiple of 14; the forward method trims automatically.

Note: weights are downloaded from facebookresearch/dinov2 on first run.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List


class DINOv2Backbone(nn.Module):
    HOOK_LAYERS = [2, 5, 8, 11]

    def __init__(self, pretrained: bool = True):
        super().__init__()
        self.model = torch.hub.load(
            'facebookresearch/dinov2',
            'dinov2_vitb14',
            pretrained=pretrained,
        )
        self.patch_size = 14
        self.embed_dim  = 768
        self.out_channels = [self.embed_dim] * 4

        self._features: dict = {}
        self._register_hooks()

    def _register_hooks(self):
        for idx in self.HOOK_LAYERS:
            self.model.blocks[idx].register_forward_hook(
                self._make_hook(idx)
            )

    def _make_hook(self, layer_idx: int):
        def hook(module, input, output):
            self._features[layer_idx] = output
        return hook

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        B, C, H, W = x.shape
        target_sizes = [(H // s, W // s) for s in [4, 8, 16, 32]]

        # DINOv2 requires H and W to be exact multiples of patch_size (14)
        H14 = (H // self.patch_size) * self.patch_size
        W14 = (W // self.patch_size) * self.patch_size
        if H14 != H or W14 != W:
            x = F.interpolate(x, size=(H14, W14), mode='bilinear', align_corners=False)

        self._features.clear()
        self.model(x)

        features = []
        for idx, (th, tw) in zip(self.HOOK_LAYERS, target_sizes):
            tokens  = self._features[idx]   # (B, N+1, D)
            patches = tokens[:, 1:]         # drop CLS

            N   = patches.shape[1]
            h_p = int(N ** 0.5)
            w_p = N // h_p

            feat = patches.transpose(1, 2).reshape(B, self.embed_dim, h_p, w_p)

            if (h_p, w_p) != (th, tw):
                feat = F.interpolate(
                    feat, size=(th, tw), mode='bilinear', align_corners=True
                )
            features.append(feat)

        return features
