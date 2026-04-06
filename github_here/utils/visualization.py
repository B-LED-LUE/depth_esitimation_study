"""
Depth map visualization utilities.
"""
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from pathlib import Path
from typing import Dict, Optional


def depth_to_colormap(
    depth: torch.Tensor,
    cmap: str = 'plasma',
    percentile_clip: float = 2.0,
) -> np.ndarray:
    """
    Convert a depth tensor to an RGB colormap image (H, W, 3) uint8.

    Args:
        depth           : (1, H, W) or (H, W)
        percentile_clip : clip bottom/top N% to enhance subtle variation.
                          Set to 0 for strict min-max normalization.
    """
    d = depth.squeeze().detach().cpu().float().numpy()
    if percentile_clip > 0:
        lo = np.percentile(d, percentile_clip)
        hi = np.percentile(d, 100 - percentile_clip)
    else:
        lo, hi = d.min(), d.max()
    if hi > lo:
        d = np.clip((d - lo) / (hi - lo), 0, 1)
    colormap = cm.get_cmap(cmap)
    rgb = (colormap(d)[:, :, :3] * 255).astype(np.uint8)
    return rgb


def compare_depth_maps(
    image: torch.Tensor,
    depth_maps: Dict[str, torch.Tensor],
    save_path: Optional[str] = 'results/comparison.png',
    cmap: str = 'plasma',
) -> None:
    """
    Visualize input image alongside depth maps from multiple backbones.

    Args:
        image      : (3, H, W), values in [0, 1]
        depth_maps : {'backbone_name': tensor(1, H, W)}
        save_path  : file path to save (None -> plt.show())
    """
    n_cols = 1 + len(depth_maps)
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    if n_cols == 1:
        axes = [axes]

    img_np = image.permute(1, 2, 0).detach().cpu().numpy()
    axes[0].imshow(np.clip(img_np, 0, 1))
    axes[0].set_title('Input', fontsize=13, fontweight='bold')
    axes[0].axis('off')

    for ax, (name, depth) in zip(axes[1:], depth_maps.items()):
        ax.imshow(depth_to_colormap(depth, cmap=cmap))
        ax.set_title(f'{name.upper()}', fontsize=13, fontweight='bold')
        ax.axis('off')

    plt.suptitle('Depth Map Comparison (Fixed DPT Decoder)', fontsize=14, y=1.02)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"  -> saved: {save_path}")
    else:
        plt.show()

    plt.close(fig)
