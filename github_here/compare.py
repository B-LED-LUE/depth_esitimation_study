"""
DPT 디코더 고정 + 백본(ResNet / ViT / DINOv2) 비교 실험 스크립트.

사용법:
    # 실제 이미지로 비교
    python compare.py --image path/to/image.jpg

    # 랜덤 노이즈로 구조 테스트 (pretrained 없이)
    python compare.py --no_pretrained

    # 특정 백본만 비교
    python compare.py --image img.jpg --backbones resnet vit

    # GT depth 있으면 정량 지표까지 계산
    python compare.py --image img.jpg --gt_depth depth.png

주의:
    - DPT 디코더는 랜덤 초기화됨.
    - 백본 자체는 pretrained 가중치를 사용하지만, 디코더는 fine-tuning 없이
      랜덤 상태이므로 depth 값 자체는 의미 없음.
    - 의미 있는 depth를 얻으려면 NYUv2 / KITTI 등 데이터셋으로 학습 필요.
    - 이 스크립트의 목적: 아키텍처 구조 확인 + 실행 속도/파라미터 수 비교.
"""
import argparse
import time
from pathlib import Path

import torch
import torchvision.transforms as T
from PIL import Image
import numpy as np

from models.depth_model import DepthModel
from models.depth_anything_v1 import DepthAnythingV1
from utils.visualization import compare_depth_maps
from utils.metrics import compute_all_metrics


INPUT_SIZE = 384          # 모든 백본 공통 입력 크기 (ResNet/ViT: 그대로 사용, DINOv2: 내부에서 14의 배수로 조정)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD  = [0.229, 0.224, 0.225]


# ─── 이미지 로드 ──────────────────────────────────────────────────────────────

def load_image_normalized(path: str, size: int) -> torch.Tensor:
    """모델 입력용: ImageNet 정규화 적용, (1, 3, H, W)."""
    tf = T.Compose([
        T.Resize((size, size)),
        T.ToTensor(),
        T.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
    return tf(Image.open(path).convert('RGB')).unsqueeze(0)


def load_image_raw(path: str, size: int) -> torch.Tensor:
    """시각화용: 정규화 없음, (3, H, W), 0~1 범위."""
    tf = T.Compose([T.Resize((size, size)), T.ToTensor()])
    return tf(Image.open(path).convert('RGB'))


# ─── 추론 ─────────────────────────────────────────────────────────────────────

@torch.no_grad()
def run_inference(
    model: DepthModel,
    x: torch.Tensor,
    device: torch.device,
) -> tuple:
    """(depth_cpu, elapsed_ms) 반환. CUDA warmup 포함."""
    model.eval()
    x = x.to(device)

    # warmup (첫 실행 시 CUDA 커널 컴파일 제외)
    _ = model(x)

    if device.type == 'cuda':
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    depth = model(x)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    elapsed_ms = (time.perf_counter() - t0) * 1000

    return depth.cpu(), elapsed_ms


def count_params(model: torch.nn.Module) -> str:
    total = sum(p.numel() for p in model.parameters())
    return f"{total / 1e6:.1f}M"


def count_params_raw(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


# ─── 메인 ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description='DPT 백본 비교 실험')
    parser.add_argument('--image',      type=str, default=None,
                        help='입력 이미지 경로 (없으면 랜덤 텐서 사용)')
    parser.add_argument('--gt_depth',   type=str, default=None,
                        help='GT depth 이미지 경로 (선택, 있으면 정량 평가)')
    parser.add_argument('--backbones',  nargs='+',
                        default=['resnet', 'vit', 'dinov2'],
                        choices=['resnet', 'vit', 'dinov2'],
                        help='비교할 백본 목록')
    parser.add_argument('--pretrained', action='store_true',  default=True)
    parser.add_argument('--no_pretrained', dest='pretrained', action='store_false')
    parser.add_argument('--features',   type=int, default=128,
                        help='DPT 내부 feature 차원 (DA V1 기본값 128)')
    parser.add_argument('--load_decoder', action='store_true', default=False,
                        help='Depth Anything V1 decoder 가중치 로드')
    parser.add_argument('--save',       type=str, default='results/comparison.png',
                        help='결과 이미지 저장 경로')
    parser.add_argument('--device',     type=str, default='auto',
                        help='auto | cuda | cpu')
    args = parser.parse_args()

    # 디바이스
    if args.device == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(args.device)
    print(f"\n디바이스: {device}")
    print(f"입력 크기: {INPUT_SIZE}×{INPUT_SIZE}")

    # 이미지 준비
    if args.image:
        x_norm = load_image_normalized(args.image, INPUT_SIZE)
        vis_img = load_image_raw(args.image, INPUT_SIZE)
    else:
        print("\n⚠  --image 미지정 → 랜덤 노이즈로 구조 테스트")
        torch.manual_seed(0)
        x_norm  = torch.randn(1, 3, INPUT_SIZE, INPUT_SIZE)
        vis_img = torch.rand(3, INPUT_SIZE, INPUT_SIZE)

    # ── 백본별 실행 ────────────────────────────────────────────────────────────
    depth_maps = {}
    stats = {}

    for backbone_name in args.backbones:
        print(f"\n{'─'*50}")
        print(f"[{backbone_name.upper()}] 로드 중...")

        # DINOv2 + --load_decoder: DA V1 exact forward pass 사용
        if backbone_name == 'dinov2' and args.load_decoder:
            model = DepthAnythingV1(pretrained=args.pretrained).to(device)
            print(f"  DA V1 전체 모델 로드 중 (exact forward pass)...")
            model.load_pretrained()
            n_params   = count_params(model)
            n_backbone = count_params(model.backbone)
            _dec_raw   = (count_params_raw(model.scratch)
                          + count_params_raw(model.projects)
                          + count_params_raw(model.resize_layers))
            n_decoder  = f"{_dec_raw / 1e6:.1f}M"
        else:
            model = DepthModel(
                backbone_name=backbone_name,
                pretrained=args.pretrained,
                features=args.features,
            ).to(device)
            if args.load_decoder:
                print(f"  Depth Anything V1 decoder 가중치 로드 중...")
                model.load_depth_anything_decoder()
            n_params   = count_params(model)
            n_backbone = count_params(model.backbone)
            n_decoder  = count_params(model.decoder)

        depth, elapsed = run_inference(model, x_norm, device)
        depth_maps[backbone_name] = depth.squeeze(0)  # (1, H, W)

        stats[backbone_name] = {
            'params_total':   n_params,
            'params_backbone': n_backbone,
            'params_decoder':  n_decoder,
            'time_ms':         elapsed,
        }

        print(f"  파라미터: {n_params} (백본 {n_backbone} + 디코더 {n_decoder})")
        print(f"  추론 시간: {elapsed:.1f} ms")
        print(f"  Depth 범위: [{depth.min():.4f}, {depth.max():.4f}]")

        del model
        if device.type == 'cuda':
            torch.cuda.empty_cache()

    # ── 정량 비교 (GT 있을 때) ─────────────────────────────────────────────────
    if args.gt_depth:
        print(f"\n{'─'*50}")
        print("정량 평가 (GT depth 기준):")
        gt = load_image_normalized(args.gt_depth, INPUT_SIZE).squeeze(0)
        for name, depth in depth_maps.items():
            metrics = compute_all_metrics(depth, gt)
            print(f"\n  [{name.upper()}]")
            for k, v in metrics.items():
                print(f"    {k}: {v:.4f}")

    # ── 요약 테이블 ────────────────────────────────────────────────────────────
    print(f"\n{'─'*50}")
    print(f"{'백본':<10} {'파라미터':>12} {'추론(ms)':>10}")
    print(f"{'─'*35}")
    for name, s in stats.items():
        print(f"{name.upper():<10} {s['params_total']:>12} {s['time_ms']:>9.1f}")

    # ── 시각화 ────────────────────────────────────────────────────────────────
    print(f"\n시각화 생성 중...")
    compare_depth_maps(
        image=vis_img,
        depth_maps=depth_maps,
        save_path=args.save,
    )


if __name__ == '__main__':
    main()
