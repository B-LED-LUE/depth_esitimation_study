"""
Depth Estimation 발전 과정 시각화.

MiDaS v2 (2020) → DPT-Large (2021) → Depth Anything V1 (2024.01) → V2 (2024.06)

사용법:
    python progression.py --image path/to/image.jpg
    python progression.py --image img.jpg --save results/progression.png
"""
import argparse
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms as T
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image

from models.midas_model import MiDaSModel
from models.depth_anything_v1 import DepthAnythingV1

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]

# 모델 메타 정보 ─ (label, year, backbone, color)
MODELS = [
    ('MiDaS v2',          '2020',    'ResNeXt-101',    '#E07B54'),
    ('DPT-Hybrid',        '2021',    'ViT-H + ResNet', '#C45BAA'),
    ('Depth Anything V1', '2024.01', 'DINOv2-B',       '#5B8DD9'),
    ('Depth Anything V2', '2024.06', 'DINOv2-B',       '#4CAF82'),
]


# ── 유틸 ──────────────────────────────────────────────────────────────────────

def depth_to_colormap(depth: torch.Tensor, pct: float = 2.0) -> np.ndarray:
    d = depth.squeeze().detach().cpu().float().numpy()
    lo, hi = np.percentile(d, pct), np.percentile(d, 100 - pct)
    d = np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1)
    return (cm.get_cmap('inferno')(d)[:, :, :3] * 255).astype(np.uint8)


@torch.no_grad()
def timed_run(model, x, device, warmup=True):
    model.eval()
    x = x.to(device)
    if warmup:
        _ = model(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    out = model(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    return out.cpu(), (time.perf_counter() - t0) * 1000


# ── 모델 로드 & 추론 ──────────────────────────────────────────────────────────

def run_all(image_path: str, device: torch.device, size: int):
    from PIL import ImageOps
    pil_img = ImageOps.exif_transpose(Image.open(image_path)).convert('RGB')

    # DA용 전처리
    da_tf = T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    x_da = da_tf(pil_img).unsqueeze(0)

    # 시각화용 (정규화 없음)
    vis_tf = T.Compose([T.Resize((size, size)), T.ToTensor()])
    vis_img = vis_tf(pil_img)

    results = {}   # name → depth tensor (1,1,H,W)

    # 1) MiDaS v2
    print(f"\n{'─'*50}")
    print("[1/4] MiDaS v2  (2020, ResNeXt-101)")
    m = MiDaSModel('MiDaS', pretrained=True).to(device)
    x_midas = m.preprocess(pil_img).to(device)
    depth, ms = timed_run(m, x_midas, device, warmup=True)
    depth = F.interpolate(depth, size=(size, size), mode='bilinear', align_corners=False)
    _print_stats(depth, ms)
    results['MiDaS v2'] = depth
    del m; _empty_cache(device)

    # 2) DPT-Hybrid
    print(f"\n{'─'*50}")
    print("[2/4] DPT-Hybrid  (2021, ViT-H + ResNet)")
    m = MiDaSModel('DPT_Hybrid', pretrained=True).to(device)
    x_dpt = m.preprocess(pil_img).to(device)
    depth, ms = timed_run(m, x_dpt, device, warmup=True)
    depth = F.interpolate(depth, size=(size, size), mode='bilinear', align_corners=False)
    _print_stats(depth, ms)
    results['DPT-Large'] = depth
    del m; _empty_cache(device)

    # 3) Depth Anything V1
    print(f"\n{'─'*50}")
    print("[3/4] Depth Anything V1  (2024.01, DINOv2-B)")
    m = DepthAnythingV1(pretrained=True).to(device)
    m.load_pretrained(version=1)
    depth, ms = timed_run(m, x_da, device, warmup=True)
    depth = F.interpolate(depth, size=(size, size), mode='bilinear', align_corners=False)
    _print_stats(depth, ms)
    results['Depth Anything V1'] = depth
    del m; _empty_cache(device)

    # 4) Depth Anything V2
    print(f"\n{'─'*50}")
    print("[4/4] Depth Anything V2  (2024.06, DINOv2-B, metric)")
    m = DepthAnythingV1(pretrained=True).to(device)
    m.load_pretrained(version=2)
    depth, ms = timed_run(m, x_da, device, warmup=True)
    depth = F.interpolate(depth, size=(size, size), mode='bilinear', align_corners=False)
    _print_stats(depth, ms)
    results['Depth Anything V2'] = depth
    del m; _empty_cache(device)

    return vis_img, results


def _print_stats(depth, ms):
    d = depth.squeeze()
    print(f"  추론 시간 : {ms:.1f} ms")
    print(f"  Depth 범위: [{d.min():.3f}, {d.max():.3f}]  std={d.std():.3f}")


def _empty_cache(device):
    if device.type == 'cuda':
        torch.cuda.empty_cache()


# ── 시각화 ────────────────────────────────────────────────────────────────────

def visualize(vis_img: torch.Tensor, results: dict, save_path: str):
    names  = list(results.keys())
    depths = list(results.values())
    n = len(names)

    fig = plt.figure(figsize=(5 * (n + 1), 6))
    gs  = fig.add_gridspec(2, n + 1,
                           height_ratios=[14, 1],
                           hspace=0.08, wspace=0.04)

    # ── 입력 이미지
    ax = fig.add_subplot(gs[0, 0])
    ax.imshow(np.clip(vis_img.permute(1, 2, 0).numpy(), 0, 1))
    ax.set_title('Input', fontsize=12, fontweight='bold', pad=6)
    ax.axis('off')

    # ── 각 모델 depth map
    for i, (name, depth, meta) in enumerate(zip(names, depths, MODELS)):
        label, year, backbone, color = meta
        ax = fig.add_subplot(gs[0, i + 1])
        ax.imshow(depth_to_colormap(depth))
        ax.set_title(f'{label}\n{year}  ·  {backbone}',
                     fontsize=10, fontweight='bold', pad=6, color=color)
        ax.axis('off')

    # ── 하단 타임라인 화살표
    ax_tl = fig.add_subplot(gs[1, 1:])
    ax_tl.axis('off')
    years  = [m[1] for m in MODELS]
    colors = [m[3] for m in MODELS]
    xs = np.linspace(0.05, 0.95, n)
    ax_tl.annotate('', xy=(0.97, 0.5), xytext=(0.03, 0.5),
                   xycoords='axes fraction',
                   arrowprops=dict(arrowstyle='->', color='gray', lw=2))
    for x, year, color in zip(xs, years, colors):
        ax_tl.plot(x, 0.5, 'o', color=color, markersize=10,
                   transform=ax_tl.transAxes, zorder=5)
        ax_tl.text(x, 0.05, year, ha='center', va='bottom', fontsize=9,
                   color=color, transform=ax_tl.transAxes, fontweight='bold')

    fig.suptitle('Monocular Depth Estimation  —  4 Years of Progress',
                 fontsize=14, fontweight='bold', y=1.01)

    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n  → 저장: {save_path}")
    plt.close(fig)


# ── 메인 ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--image',  default=None,
                        help='단일 이미지 경로. 미지정 시 test_images/ 전체 실행')
    parser.add_argument('--save',   default='results/progression.png')
    parser.add_argument('--size',   type=int, default=518)
    parser.add_argument('--device', default='auto')
    args = parser.parse_args()

    device = torch.device(
        ('cuda' if torch.cuda.is_available() else 'cpu')
        if args.device == 'auto' else args.device
    )

    # 이미지 목록 결정
    if args.image:
        images = [Path(args.image)]
        saves  = [args.save]
    else:
        img_dir = Path('test_images')
        images  = sorted(img_dir.glob('*.jpg')) + sorted(img_dir.glob('*.png'))
        saves   = [f'results/progression_{p.stem}.png' for p in images]

    print(f"디바이스: {device}  |  해상도: {args.size}  |  이미지 {len(images)}장\n")

    for img_path, save_path in zip(images, saves):
        print(f"\n{'═'*55}")
        print(f"  {img_path.name}")
        print(f"{'═'*55}")
        vis_img, results = run_all(str(img_path), device, args.size)
        visualize(vis_img, results, save_path)
        print()


if __name__ == '__main__':
    main()
