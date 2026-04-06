"""
Standard depth estimation evaluation metrics.

Commonly used in NYUv2 / KITTI benchmarks.
Only called when a GT depth map is provided; otherwise compare.py
performs visual comparison only.
"""
import torch
import torch.nn.functional as F
from typing import Dict


def _align(pred: torch.Tensor, gt: torch.Tensor):
    """Interpolate pred to gt spatial size if they differ."""
    if pred.shape != gt.shape:
        pred = F.interpolate(
            pred, size=gt.shape[-2:], mode='bilinear', align_corners=True
        )
    return pred


def abs_rel(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Absolute Relative Error: mean(|pred - gt| / gt)"""
    pred = _align(pred, gt)
    return ((pred - gt).abs() / gt.clamp(min=1e-6)).mean().item()


def rmse(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Root Mean Squared Error."""
    pred = _align(pred, gt)
    return ((pred - gt) ** 2).mean().sqrt().item()


def delta_accuracy(
    pred: torch.Tensor, gt: torch.Tensor, threshold: float = 1.25
) -> float:
    """Percentage of pixels where max(pred/gt, gt/pred) < threshold."""
    pred = _align(pred, gt)
    ratio = torch.maximum(
        pred / gt.clamp(min=1e-6),
        gt   / pred.clamp(min=1e-6),
    )
    return (ratio < threshold).float().mean().item()


def silog(pred: torch.Tensor, gt: torch.Tensor) -> float:
    """Scale-Invariant Log Error — measures structural accuracy
    independent of depth scale."""
    pred = _align(pred, gt)
    log_diff = torch.log(pred.clamp(min=1e-6)) - torch.log(gt.clamp(min=1e-6))
    return (log_diff ** 2).mean().item() - (log_diff.mean().item() ** 2)


def compute_all_metrics(
    pred: torch.Tensor, gt: torch.Tensor
) -> Dict[str, float]:
    return {
        'AbsRel':   abs_rel(pred, gt),
        'RMSE':     rmse(pred, gt),
        'δ<1.25':   delta_accuracy(pred, gt, 1.25),
        'δ<1.25²':  delta_accuracy(pred, gt, 1.25 ** 2),
        'SILog':    silog(pred, gt),
    }
