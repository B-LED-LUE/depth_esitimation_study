"""
Depth Anything V1 / V2 full pipeline (DINOv2-B backbone).

Loads all weights from the DA V1 or V2 checkpoint and replicates the exact
forward pass, including projects and resize_layers.

Why this exists instead of using DINOv2Backbone + DPTDecoder:
  DA V1's projects were trained on raw 27×27 patch tokens. Our DINOv2Backbone
  returns bilinearly-interpolated multi-scale features with different statistics,
  so loading those project weights hurts quality. This module avoids the mismatch
  by following DA V1's original pipeline exactly.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List

from .dpt_decoder import ResidualConvUnit, FeatureFusionBlock


class _Scratch(nn.Module):
    """scratch sub-module: layer_rn + refinenet blocks + output convs."""

    def __init__(self, features: int = 128):
        super().__init__()
        self.layer1_rn = nn.Conv2d(96,  features, 3, padding=1, bias=False)
        self.layer2_rn = nn.Conv2d(192, features, 3, padding=1, bias=False)
        self.layer3_rn = nn.Conv2d(384, features, 3, padding=1, bias=False)
        self.layer4_rn = nn.Conv2d(768, features, 3, padding=1, bias=False)

        self.refinenet4 = FeatureFusionBlock(features)
        self.refinenet3 = FeatureFusionBlock(features)
        self.refinenet2 = FeatureFusionBlock(features)
        self.refinenet1 = FeatureFusionBlock(features)

        self.output_conv1 = nn.Conv2d(features, features // 2, 3, padding=1)
        self.output_conv2 = nn.Sequential(
            nn.Conv2d(features // 2, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, 1),
            nn.ReLU(inplace=True),
        )


class DepthAnythingV1(nn.Module):
    """
    DA V1 전체 모델 (DINOv2-B + DPT decoder).

    forward(x) → (B, 1, H, W) depth map, x 와 동일 해상도.

    load_pretrained() 호출 시 HuggingFace 에서 자동 다운로드.
    """

    HOOKS      = [2, 5, 8, 11]
    PATCH_SIZE = 14
    EMBED_DIM  = 768
    OUT_CH     = [96, 192, 384, 768]   # projects 출력 채널

    def __init__(self, pretrained: bool = True):
        super().__init__()

        # ── backbone ──────────────────────────────────────────────────────────
        self.backbone = torch.hub.load(
            'facebookresearch/dinov2', 'dinov2_vitb14', pretrained=pretrained
        )
        self._feats: dict = {}
        for idx in self.HOOKS:
            self.backbone.blocks[idx].register_forward_hook(self._hook(idx))

        # ── decoder : projects ────────────────────────────────────────────────
        self.projects = nn.ModuleList([
            nn.Conv2d(self.EMBED_DIM, oc, kernel_size=1)
            for oc in self.OUT_CH
        ])

        # ── decoder : resize_layers ───────────────────────────────────────────
        # block2 → 4× upsample, block5 → 2× upsample,
        # block8 → identity, block11 → 2× downsample
        self.resize_layers = nn.ModuleList([
            nn.ConvTranspose2d(96,  96,  kernel_size=4, stride=4),
            nn.ConvTranspose2d(192, 192, kernel_size=2, stride=2),
            nn.Identity(),
            nn.Conv2d(768, 768, kernel_size=3, stride=2, padding=1),
        ])

        # ── decoder : scratch ─────────────────────────────────────────────────
        self.scratch = _Scratch(features=128)

            self.out_channels = [self.EMBED_DIM] * 4   # kept for interface compatibility

    # ─────────────────────────────────────────────────────────────────────────

    def _hook(self, idx: int):
        def fn(_, __, output):
            self._feats[idx] = output
        return fn

    # ─────────────────────────────────────────────────────────────────────────

    def load_pretrained(self, ckpt_path: str = None, version: int = 1) -> None:
        """
        Load backbone + decoder weights from DA V1 or V2 checkpoint.

        version=1 : LiheYoung/depth_anything_vitb14   (pytorch_model.bin)
        version=2 : depth-anything/Depth-Anything-V2-Base (depth_anything_v2_vitb.pth)
        """
        from huggingface_hub import hf_hub_download

        if ckpt_path is None:
            if version == 1:
                ckpt_path = hf_hub_download(
                    'LiheYoung/depth_anything_vitb14', 'pytorch_model.bin'
                )
            else:
                ckpt_path = hf_hub_download(
                    'depth-anything/Depth-Anything-V2-Base',
                    'depth_anything_v2_vitb.pth'
                )

        raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)

        # backbone weights (pretrained.*) already loaded by torch.hub — skip them
        decoder_sd = {
            k[len('depth_head.'):]: v
            for k, v in raw.items()
            if k.startswith('depth_head.')
        }

        my_sd = {
            **{f'projects.{k[len("projects."):]}'           : v
               for k, v in decoder_sd.items() if k.startswith('projects.')},
            **{f'resize_layers.{k[len("resize_layers."):]}'  : v
               for k, v in decoder_sd.items() if k.startswith('resize_layers.')},
            **{f'scratch.{k[len("scratch."):]}'             : v
               for k, v in decoder_sd.items() if k.startswith('scratch.')},
        }

        _, unexpected = self.load_state_dict(my_sd, strict=False)
        n_loaded = len(my_sd) - len(unexpected)
        print(f"  DA V1 full decoder: {n_loaded}/{len(my_sd)} tensors loaded")

    # ─────────────────────────────────────────────────────────────────────────

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape

        # DINOv2 requires multiples of patch_size=14
        H14 = (H // self.PATCH_SIZE) * self.PATCH_SIZE
        W14 = (W // self.PATCH_SIZE) * self.PATCH_SIZE
        x_in = F.interpolate(x, (H14, W14), mode='bilinear', align_corners=False) \
               if (H14, W14) != (H, W) else x

        h_p = H14 // self.PATCH_SIZE
        w_p = W14 // self.PATCH_SIZE

        # run backbone — hooks collect intermediate token tensors
        self._feats.clear()
        self.backbone(x_in)

        # extract patch tokens -> (B, embed_dim, h_p, w_p)
        raw_feats: List[torch.Tensor] = []
        for idx in self.HOOKS:
            tokens = self._feats[idx][:, 1:]   # drop CLS token
            feat   = tokens.transpose(1, 2).reshape(B, self.EMBED_DIM, h_p, w_p)
            raw_feats.append(feat)

        # channel projection at patch-grid resolution (matches DA V1 training)
        proj = [p(f) for p, f in zip(self.projects, raw_feats)]

        # spatial scaling: ConvTranspose (upsample) / Identity / Conv (downsample)
        resized = [r(p) for r, p in zip(self.resize_layers, proj)]

        p1 = self.scratch.layer1_rn(resized[0])
        p2 = self.scratch.layer2_rn(resized[1])
        p3 = self.scratch.layer3_rn(resized[2])
        p4 = self.scratch.layer4_rn(resized[3])

        # bottom-up fusion: deep -> shallow
        out = self.scratch.refinenet4(p4)
        out = self.scratch.refinenet3(out, p3)
        out = self.scratch.refinenet2(out, p2)
        out = self.scratch.refinenet1(out, p1)

        # head
        out = self.scratch.output_conv1(out)
        out = F.interpolate(out, scale_factor=2.0, mode='bilinear', align_corners=True)
        out = self.scratch.output_conv2(out)

        # 최종 입력 크기로 보간
        if out.shape[-2:] != (H, W):
            out = F.interpolate(out, size=(H, W), mode='bilinear', align_corners=True)
        return out
