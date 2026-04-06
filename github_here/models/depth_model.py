"""
Full depth estimation model: backbone + DPT decoder.

Usage:
    model = DepthModel(backbone_name='vit', pretrained=True)
    depth = model(image)   # (B, 1, H, W)

    # Load Depth Anything V1 decoder weights
    model.load_depth_anything_decoder()
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbones.resnet  import ResNetBackbone
from .backbones.vit     import ViTBackbone
from .backbones.dinov2  import DINOv2Backbone
from .dpt_decoder       import DPTDecoder


BACKBONES = {
    'resnet': ResNetBackbone,
    'vit':    ViTBackbone,
    'dinov2': DINOv2Backbone,
}


class DepthModel(nn.Module):
    """
    Args:
        backbone_name : 'resnet' | 'vit' | 'dinov2'
        pretrained    : use pretrained backbone weights
        features      : DPT internal feature dim (default 128, same as DA V1)
    """

    def __init__(
        self,
        backbone_name: str = 'resnet',
        pretrained: bool = True,
        features: int = 128,
    ):
        super().__init__()
        assert backbone_name in BACKBONES, \
            f"backbone must be one of {list(BACKBONES.keys())}"

        self.backbone_name = backbone_name
        self.backbone = BACKBONES[backbone_name](pretrained=pretrained)
        self.decoder  = DPTDecoder(
            in_channels=self.backbone.out_channels,
            features=features,
        )

    def load_depth_anything_decoder(self, ckpt_path: str = None) -> None:
        """
        Load decoder weights from Depth Anything V1 (LiheYoung/depth_anything_vitb14).

        ViT / DINOv2 backbones (embed_dim=768):
            scratch.* fully loadable (shape match)
        ResNet backbone:
            only scratch.layer*_rn / refinenet* / output_conv* loadable;
            projects stay randomly initialized (channel mismatch)
        """
        from huggingface_hub import hf_hub_download

        if ckpt_path is None:
            ckpt_path = hf_hub_download(
                'LiheYoung/depth_anything_vitb14', 'pytorch_model.bin'
            )

        raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)

        # Extract scratch.* only.
        # projects are excluded: DA V1 projects expect raw 27×27 patch tokens,
        # but our backbone outputs bilinearly-interpolated multi-scale features
        # with different statistics — loading mismatched weights hurts quality.
        da_decoder = {
            k[len('depth_head.'):]: v
            for k, v in raw.items()
            if k.startswith('depth_head.scratch.')
        }

        my_state  = self.decoder.state_dict()
        load_dict = {
            k: v for k, v in da_decoder.items()
            if k in my_state and my_state[k].shape == v.shape
        }
        skipped = [k for k in da_decoder if k not in load_dict]

        self.decoder.load_state_dict(load_dict, strict=False)
        print(f"  Decoder: {len(load_dict)}/{len(my_state)} tensors loaded "
              f"from Depth Anything V1")
        if skipped:
            print(f"  Shape mismatch (random init kept): {skipped}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x : (B, 3, H, W) input image
        Returns:
            depth : (B, 1, H, W) depth map at input resolution
        """
        features = self.backbone(x)
        depth    = self.decoder(features)   # (B, 1, H/2, W/2)

        if depth.shape[-2:] != x.shape[-2:]:
            depth = F.interpolate(
                depth, size=x.shape[-2:],
                mode='bilinear', align_corners=True
            )
        return depth
