# Monocular Depth Estimation — 4 Years of Progress

Visualizing the evolution of monocular depth estimation from CNN-era MiDaS to metric-depth Depth Anything V2, using a unified inference pipeline.

Here is the link for further explanation of Depth Estimation[https://medium.com/p/8c513d322ee1?postPublishedType=initial]

---

## Models

| Model | Year | Backbone | Output Type |
|-------|------|----------|-------------|
| **MiDaS v2** | 2020 | ResNeXt-101 | Relative disparity |
| **DPT-Hybrid** | 2021 | ViT-B/16 + ResNet-50 | Relative disparity |
| **Depth Anything V1** | 2024.01 | DINOv2-B | Affine-invariant depth |
| **Depth Anything V2** | 2024.06 | DINOv2-B | Metric depth (meters) |

---

## Results

### Shopping Arcade (structured indoor scene)
![arcade](results/progression.png)

### Bamboo Forest (outdoor)
![outdoor](results/progression_outdoor.png)

### Street Scene (urban, multiple objects)
![street](results/progression_street.png)

### Indoor Room (furniture, depth variation)
![indoor](results/progression_indoor.png)

### Portrait (people, foreground/background)
![portrait](results/progression_portrait.png)

---

## Key Findings

**V1 → V2 improvement is consistent across all scenes.**
Depth Anything V2 produces sharper object boundaries and cleaner separation between foreground and background, thanks to synthetic training data (Hypersim, Virtual KITTI) with pixel-accurate ground truth.

**DPT-Hybrid outperforms DA on structured/architectural scenes.**
MiDaS training data (ReDWeb, DIML, MegaDepth) is rich in architectural and indoor scenes, giving DPT an advantage on corridors and buildings. On general scenes — people, streets, outdoor — DA V1/V2 win clearly.

**Why DA depth maps look smoother (blurrier edges).**
Real-world depth sensors produce spatially smooth ground truth. DA V1 also uses MiDaS pseudo-labels, inheriting that smoothness. DA V2 partially fixes this with synthetic data (rendered ground truth has sharp edges), which is why V2 looks crisper than V1.

---

## Project Structure

```
.
├── models/
│   ├── backbones/
│   │   ├── resnet.py          # ResNet-50 multi-scale feature extractor
│   │   ├── vit.py             # ViT-B/16 with forward hooks
│   │   └── dinov2.py          # DINOv2-B with forward hooks
│   ├── dpt_decoder.py         # DA V1-compatible DPT decoder
│   ├── depth_model.py         # Backbone + decoder wrapper (backbone swap experiment)
│   ├── depth_anything_v1.py   # Full DA V1 / V2 pipeline (exact forward pass)
│   └── midas_model.py         # MiDaS v2 / DPT-Hybrid wrapper (torch.hub)
├── utils/
│   ├── visualization.py       # Colormap rendering, side-by-side plots
│   └── metrics.py             # AbsRel, RMSE, δ<1.25, SILog
├── compare.py                 # Backbone swap experiment (ResNet / ViT / DINOv2)
├── progression.py             # 4-model progression visualization
├── requirements.txt
└── README.md
```

---

## Installation

```bash
pip install -r requirements.txt
```

Model weights are downloaded automatically on first run via `torch.hub` and `huggingface_hub`.

---

## Usage

### Progression visualization (recommended)

```bash
# single image
python progression.py --image path/to/image.jpg

# all images in test_images/ folder
python progression.py
```

Output saved to `results/progression_<name>.png`.

### Backbone swap experiment

```bash
# random decoder (architecture test only)
python compare.py --no_pretrained

# with pretrained DA V1 decoder weights
python compare.py --image path/to/image.jpg --load_decoder

# specific backbones only
python compare.py --image img.jpg --backbones resnet vit
```

---

## Architecture Notes

### DPT Decoder (`models/dpt_decoder.py`)

Mirrors the `depth_head` in `LiheYoung/depth_anything_vitb14` exactly, so pretrained weights load without modification:

```
projects      : backbone channels -> [96, 192, 384, 768]  (1×1 conv)
scratch.layer*_rn : [96/192/384/768] -> 128               (3×3 conv)
scratch.refinenet4-1 : FeatureFusionBlock(128)             (2× upsample each)
scratch.output_conv1/2 : 128 -> 64 -> 32 -> 1
```

### Why `projects` weights are not loaded for backbone swap

DA V1's `projects` were trained on raw 27×27 DINOv2 patch tokens. Our backbone outputs bilinearly-interpolated multi-scale features at different spatial resolutions — the input statistics don't match, and loading those weights hurts quality. Only `scratch.*` (invariant to spatial resolution) is loaded.

For DINOv2 + `--load_decoder`, `DepthAnythingV1` is used instead, which replicates the exact DA V1 forward pass including `projects` and `resize_layers`.

---

## Acknowledgements

- [MiDaS](https://github.com/isl-org/MiDaS) — intel-isl/MiDaS
- [Depth Anything V1](https://github.com/LiheYoung/Depth-Anything) — LiheYoung
- [Depth Anything V2](https://github.com/DepthAnything/Depth-Anything-V2) — DepthAnything
- [DINOv2](https://github.com/facebookresearch/dinov2) — Meta AI
