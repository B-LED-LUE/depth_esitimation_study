"""
ViT-B/16 backbone (via timm).

Attaches forward hooks to 4 intermediate layers and converts
patch tokens into spatial feature maps expected by the DPT decoder.

Pipeline:
    1. Hook on blocks[layer_idx] -> (B, N+1, D)  (N+1 = CLS + patch tokens)
    2. Drop CLS token            -> (B, N, D)
    3. Reshape                   -> (B, D, h_p, w_p)
    4. Interpolate               -> (B, D, H/s, W/s)  for s in [4, 8, 16, 32]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
import timm
from typing import List


class ViTBackbone(nn.Module):
    HOOK_LAYERS = [2, 5, 8, 11]   # shallow -> deep

    def __init__(self, pretrained: bool = True):
        super().__init__()
        # vit_base_patch16_384: patch_size=16, embed_dim=768, 12 layers
        self.model = timm.create_model(
            'vit_base_patch16_384', pretrained=pretrained
        )
        self.patch_size = 16
        self.embed_dim = 768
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

        self._features.clear()
        self.model(x)

        features = []
        for idx, (th, tw) in zip(self.HOOK_LAYERS, target_sizes):
            tokens  = self._features[idx]   # (B, N+1, D)
            patches = tokens[:, 1:]         # drop CLS: (B, N, D)

            N   = patches.shape[1]
            h_p = int(N ** 0.5)
            w_p = N // h_p

            feat = patches.transpose(1, 2).reshape(B, self.embed_dim, h_p, w_p)

            if (h_p, w_p) != (th, tw):
                feat = F.interpolate(
                    feat, size=(th, tw), mode='bilinear', align_corners=True
                )
            features.append(feat)

        return features   # [stride4, stride8, stride16, stride32]
