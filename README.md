# Lung Histopathology Classification — Hybrid CNN-Transformer

PyTorch implementation scaffold based on the methodology in the research paper:

**A Lightweight Hybrid CNN-Transformer Architecture with CBAM Attention and Grad-CAM Explainability for Lung Cancer Histopathology Classification**

## Architecture

- ImageNet-pretrained EfficientNet-B0 backbone
- Multi-scale feature extraction (24, 80 and 1280 channels)
- Multi-scale feature fusion to 256 channels
- CBAM channel and spatial attention with residual connection
- Two-layer Transformer encoder (4 attention heads)
- Temperature-scaled attention pooling
- Three-class classification head
- Stratified 5-fold cross-validation and out-of-fold metrics

## Dataset structure

Place the LC25000 lung subset into three class folders:

```text
dataset/
├── lung_aca/
├── lung_n/
└── lung_scc/
```

The folder names can differ; `torchvision.datasets.ImageFolder` reads class names from subfolder names.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
```

## Run

```bash
python lung_cancer_hybrid.py --data ./dataset --output ./outputs
```

Optional smaller test run:

```bash
python lung_cancer_hybrid.py --data ./dataset --epochs 1 --batch-size 4
```

The full paper configuration uses 5-fold cross-validation, batch size 16, up to 20 epochs, AdamW, and early stopping.

## Outputs

- `outputs/model_fold_1.pth` through `model_fold_5.pth`
- `outputs/metrics.json`
- `outputs/oof_probabilities.npy`

## Important reproducibility note

This code is an implementation based on the architecture and hyperparameters described in the paper, not a recovered original codebase. Some low-level implementation choices (for example, exact EfficientNet feature taps, augmentation order, and training details) are not fully specified in the paper and may need adjustment to reproduce its reported results. Do not claim the paper's reported accuracy from a run unless you have independently reproduced it.

This is an academic research prototype, not a medical diagnostic device.
