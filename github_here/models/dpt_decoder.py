"""
DPT (Dense Prediction Transformer) decoder — Depth Anything V1 compatible.

Architecture mirrors the depth_head in LiheYoung/depth_anything_vitb14 so
that pretrained weights can be loaded directly via load_depth_anything_decoder().

Default hyper-parameters match DA V1:
    features    = 128
    out_channels = [96, 192, 384, 768]

Backbone compatibility:
    ViT / DINOv2 (embed_dim=768): projects + scratch fully loadable from DA V1
    ResNet (channels 256/512/1024/2048): only scratch.* loadable; projects are
        randomly initialized (channel dims differ from DA V1's 768-input weights)
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Optional


class ResidualConvUnit(nn.Module):
    """Two 3×3 convs with residual skip. Matches DA V1's ResidualConvUnit."""

    def __init__(self, features: int):
        super().__init__()
        self.activation = nn.ReLU(inplace=False)
        self.conv1 = nn.Conv2d(features, features, 3, padding=1, bias=True)
        self.conv2 = nn.Conv2d(features, features, 3, padding=1, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.activation(x)
        out = self.conv1(out)
        out = self.activation(out)
        out = self.conv2(out)
        return out + x


class FeatureFusionBlock(nn.Module):
    """
    DA V1-compatible FeatureFusionBlock.

    forward(x, skip=None):
        if skip: x = x + resConfUnit1(skip)
        x = resConfUnit2(x)
        x = 2× bilinear upsample
        x = out_conv(x)
    """

    def __init__(self, features: int):
        super().__init__()
        self.resConfUnit1 = ResidualConvUnit(features)
        self.resConfUnit2 = ResidualConvUnit(features)
        self.out_conv = nn.Conv2d(features, features, kernel_size=1)

    def forward(
        self, x: torch.Tensor, skip: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        if skip is not None:
            if skip.shape[-2:] != x.shape[-2:]:
                skip = F.interpolate(
                    skip, size=x.shape[-2:], mode='bilinear', align_corners=True
                )
            x = x + self.resConfUnit1(skip)
        x = self.resConfUnit2(x)
        x = F.interpolate(x, scale_factor=2.0, mode='bilinear', align_corners=True)
        return self.out_conv(x)


class DPTDecoder(nn.Module):
    """
    Depth Anything V1 compatible DPT decoder.

    Args:
        in_channels  : channel dims of the 4 backbone feature scales [c1,c2,c3,c4]
        features     : internal channel dim of scratch (default 128, same as DA V1)
        out_channels : intermediate channel dims after projects
                       (default [96,192,384,768], same as DA V1)

    Forward:
        features_list : [f1, f2, f3, f4]  stride 4 -> 32
        returns       : (B, 1, H/2, W/2) — DepthModel upsamples to input size
    """

    _DEFAULT_OUT_CH = [96, 192, 384, 768]

    def __init__(
        self,
        in_channels: List[int],
        features: int = 128,
        out_channels: Optional[List[int]] = None,
    ):
        super().__init__()
        if out_channels is None:
            out_channels = self._DEFAULT_OUT_CH

        # 1x1 projection: backbone channels -> intermediate channels
        self.projects = nn.ModuleList([
            nn.Conv2d(ic, oc, kernel_size=1)
            for ic, oc in zip(in_channels, out_channels)
        ])

        # scratch — same naming as DA V1 for weight loading compatibility
        scratch = nn.Module()
        for i, oc in enumerate(out_channels, start=1):
            setattr(scratch, f'layer{i}_rn',
                    nn.Conv2d(oc, features, kernel_size=3, padding=1, bias=False))

        scratch.refinenet4 = FeatureFusionBlock(features)
        scratch.refinenet3 = FeatureFusionBlock(features)
        scratch.refinenet2 = FeatureFusionBlock(features)
        scratch.refinenet1 = FeatureFusionBlock(features)

        scratch.output_conv1 = nn.Conv2d(features, features // 2, kernel_size=3, padding=1)
        scratch.output_conv2 = nn.Sequential(
            nn.Conv2d(features // 2, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 1, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.scratch = scratch

    def forward(self, features_list: List[torch.Tensor]) -> torch.Tensor:
        f1, f2, f3, f4 = features_list   # stride 4, 8, 16, 32

        # channel projection + 3×3 scratch conv
        p1 = self.scratch.layer1_rn(self.projects[0](f1))
        p2 = self.scratch.layer2_rn(self.projects[1](f2))
        p3 = self.scratch.layer3_rn(self.projects[2](f3))
        p4 = self.scratch.layer4_rn(self.projects[3](f4))

        # bottom-up fusion: deep -> shallow, 2× upsample at each step
        out = self.scratch.refinenet4(p4)
        out = self.scratch.refinenet3(out, p3)
        out = self.scratch.refinenet2(out, p2)
        out = self.scratch.refinenet1(out, p1)

        # head
        out = self.scratch.output_conv1(out)
        out = F.interpolate(out, scale_factor=2.0, mode='bilinear', align_corners=True)
        out = self.scratch.output_conv2(out)
        return out
