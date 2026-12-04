<div align="center">

# Parallax: Streaming Polyp Segmentation via Spatial and Temporal References

<p align="center">
  <a href="https://arxiv.org/abs/2612.04845"><img src="https://img.shields.io/badge/arXiv-2612.04845-b31b1b.svg" alt="arXiv"></a>
  <a href="https://drive.google.com/file/d/1dHMJZR9eQHRRtVWXhMom44tXFEyBusPQ/view?usp=sharing"><img src="https://img.shields.io/badge/Google%20Drive-Checkpoint-4285F4.svg" alt="Checkpoint"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg" alt="License"></a>
  <img src="https://img.shields.io/badge/Python-3.10%2B-blue.svg" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-2.5%2B-ee4c2c.svg" alt="PyTorch">
</p>

**Yuyan Zhang**<sup>1</sup>, **Lei Zhang**<sup>1</sup>, **Maozhe Li**<sup>1</sup>, **Bowen Du**<sup>1</sup>, **Yangqin Feng**<sup>2</sup>, **Xu Zhang**<sup>1</sup>, **Yan Wang**<sup>1</sup>

<sup>1</sup>Sichuan University &nbsp;&nbsp; <sup>2</sup>Singapore Eye Research Institute

</div>

<p align="center">
  <img src="assets/teaser.png" width="95%" alt="Parallax teaser: segmentation by comparison, accuracy and throughput">
</p>

---

## 📢 News & Updates
- **[2026-12]** Paper released on [arXiv](https://arxiv.org/abs/2612.04845)! Inference, evaluation, and training code along with the **SUN-SEG** pretrained checkpoint are released.

---

## ✨ Overview

**Parallax** is a causal streaming framework for online video polyp segmentation. Rather than relying on heavy temporal aggregators or growing memory banks, Parallax formulates segmentation around two explicit background comparisons:

- **Spatial Reference**: Estimates per-frame background mean and variance weighted by predicted background probabilities, encoding each location by its standardized departure from the surrounding mucosa.
- **Temporal Reference & Protected Delta Rule**: Aligns a fixed-size, spatially indexed matrix state across frames via learned local correspondences and constrains queries, keys, and erase directions to the subspace orthogonal to the current background direction—preventing dominant background responses from overwriting foreground history.
- **Real-Time Constant-Memory Streaming**: Runs causally at **85.5 images/s** (448 × 448, batch size 1, FP32 on an RTX 5090) with constant memory overhead independent of video length.

<p align="center">
  <img src="assets/architecture.png" width="95%" alt="Parallax architecture overview">
</p>

### 📊 Main Results

| Model | SUN-SEG-Easy Dice | SUN-SEG-Hard Dice | CVC-ClinicDB Dice | PolypGen (C6) Dice | Kvasir-SEG Dice | #Params | Speed (RTX 5090) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Parallax** *(single-frame)* | 85.76 | 86.91 | 92.53 | 64.63 | **91.49** | — | 104.8 image/s |
| **Parallax** *(full)* | **86.82** | **88.06** | **92.55** | **70.30** | — | 70.33M | 85.50 image/s |

---

## 🛠️ Installation

Python **3.10+** and PyTorch **2.5+** are required.

```bash
git clone https://github.com/yuyanzz/parallax.git
cd parallax

conda create -n parallax python=3.10 -y
conda activate parallax

# Install PyTorch matching your CUDA version (see https://pytorch.org/get-started/locally/)
pip install torch>=2.5 torchvision

# Install remaining dependencies
pip install -r requirements.txt
```

---

## 📦 Pretrained Weights

### 1. SUN-SEG Checkpoint (Inference & Evaluation)

| Backbone | Input Size | Easy Dice (%) | Hard Dice (%) | SHA-256 (prefix) | Download |
| :--- | :---: | :---: | :---: | :--- | :--- |
| Hiera-Base+ | 448 × 448 | 86.82 | 88.06 | `6c3080f3...` | [Google Drive](https://drive.google.com/file/d/1dHMJZR9eQHRRtVWXhMom44tXFEyBusPQ/view?usp=sharing) |

Download the checkpoint and place it under `checkpoints/parallax_hiera_baseplus_sunseg.pt` (you can use `gdown` or download manually via browser):

```bash
mkdir -p checkpoints
pip install gdown
gdown "https://drive.google.com/uc?id=1dHMJZR9eQHRRtVWXhMom44tXFEyBusPQ" -O checkpoints/parallax_hiera_baseplus_sunseg.pt

# Verify integrity (Linux: sha256sum -c checksums.sha256 | macOS: shasum -a 256 -c checksums.sha256)
shasum -a 256 -c checksums.sha256
```

### 2. SAM 2.1 Encoder Weights (For Training From Scratch)

Training initializes the Hiera image encoder trunk from official Meta **SAM 2.1** weights:

```bash
mkdir -p checkpoints
# Hiera-Base+ (default)
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_base_plus.pt -P checkpoints/
# Hiera-Small (optional)
wget https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt -P checkpoints/
```

---

## 📁 Dataset Preparation

### Where to Download

1. **SUN-SEG** *(Ji et al., MIR 2022)*:
   - Raw frames come from the official **SUN Database** (request academic access via Nagoya University / Showa University).
   - Dense segmentation masks and split structure are provided in **[GewelsJI/VPS](https://github.com/GewelsJI/VPS)** (follow `docs/DATA_PREPARATION.md`).
2. **CVC-ClinicDB** *(Bernal et al., CMIG 2015)*:
   - Download from **[Grand Challenge CVC-ClinicDB](https://polyp.grand-challenge.org/CVCClinicDB/)**
3. **PolypGen** *(Ali et al., Scientific Data 2023)*:
   - Download from **[Synapse (syn26376615)](https://www.synapse.org/#!Synapse:syn26376615/wiki/613312)** (`doi:10.7303/syn26376615`; requires a free Synapse account).
4. **Kvasir-SEG** *(Jha et al., MMM 2020)*:
   - Download from **[Simula Kvasir-SEG](https://datasets.simula.no/kvasir-seg/)** (`https://datasets.simula.no/downloads/kvasir-seg.zip`).

### Organize Data Like This

```text
parallax/
├── checkpoints/
│   ├── parallax_hiera_baseplus_sunseg.pt
│   └── sam2.1_hiera_base_plus.pt
└── data/
    ├── SUN-SEG/
    │   ├── train.csv
    │   ├── val.csv
    │   ├── test.csv              # Easy / Hard / Seen / Unseen manifests
    │   ├── TrainDataset/
    │   │   ├── Frame/<case_id>/*.jpg
    │   │   └── GT/<case_id>/*.png
    │   ├── TestEasyDataset/
    │   │   ├── Seen/{Frame,GT}/...
    │   │   └── Unseen/{Frame,GT}/...
    │   └── TestHardDataset/
    │       ├── Seen/{Frame,GT}/...
    │       └── Unseen/{Frame,GT}/...
    ├── CVC-ClinicDB/
    │   ├── train.csv
    │   ├── val.csv
    │   ├── test.csv
    │   ├── images/*.png
    │   └── masks/*.png
    ├── PolypGen/
    │   ├── train.csv             # Centers C1–C5 (positive + negative sequences)
    │   ├── val.csv
    │   ├── test.csv              # Held-out Center C6 (8 sequences, 432 frames)
    │   └── ...
    └── Kvasir-SEG/
        ├── train.csv             # 810 images
        ├── val.csv               # 90 images
        ├── test.csv              # 100 images
        ├── images/*.jpg
        └── masks/*.jpg
```

Each `train.csv` / `val.csv` / `test.csv` file expected by `main.py` has four columns with paths relative to `--data`:

```csv
video,frame,image,mask
case1_1,0,TrainDataset/Frame/case1_1/00001.jpg,TrainDataset/GT/case1_1/00001.png
case1_1,1,TrainDataset/Frame/case1_1/00002.jpg,TrainDataset/GT/case1_1/00002.png
```

- `video`: unique video/sequence identifier (disjoint across `train`, `val`, and `test`).
- `frame`: unique integer frame index within each `video` (used to compute frame interval $\Delta t$ and enforce causal ordering).
- `image`, `mask`: relative paths to RGB image and binary mask (`0` = background, any value `> 0` = foreground).

---

## 🚀 Inference

### Segment a Folder of Video Frames

Put one video's ordered `.jpg` / `.jpeg` / `.png` frames into `frames/` and run:

```bash
python inference.py \
  --input frames/ \
  --output predictions/ \
  --checkpoint checkpoints/parallax_hiera_baseplus_sunseg.pt
```

Options:
- `--device cpu`: run on CPU when CUDA is unavailable.
- `--frame-only`: evaluate only the Spatial Reference branch without temporal state.
- `--backbone {base_plus,small}`: select backbone variant (default: `base_plus`).

`inference.py` reads frames in natural filename order, maintains the recurrent state causally across the sequence, and writes native-resolution binary PNG masks (`0` / `255`) into `predictions/`.

### Streaming Python API

```python
import torch
from parallax import Parallax

model = Parallax(variant="base_plus").eval()
state = None
with torch.inference_mode():
    for image, valid in video_frames:  # image: (1, 3, H, W), valid: (1, 1, H, W)
        out = model(image, valid, state)
        logits, state = out["mask"], out["state"]
```

---

## 🧪 Evaluation

To evaluate a trained checkpoint using `test.csv` (reporting $S_\alpha$, $E_\phi^{mn}$, $F_\beta^w$, and Dice at native ground-truth resolution in FP32 with threshold 0.5 and frame-mean aggregation):

```bash
python main.py test \
  --data data/SUN-SEG \
  --checkpoint checkpoints/parallax_hiera_baseplus_sunseg.pt
```

Validation split (Dice):

```bash
python main.py val \
  --data data/SUN-SEG \
  --checkpoint checkpoints/parallax_hiera_baseplus_sunseg.pt
```

Add `--frame-only` to disable temporal memory during evaluation, or `--stretch` for datasets resized directly to square instead of letterboxing (used on CVC-ClinicDB and PolypGen in the paper).

---

## 🏋️ Training

Train **Parallax** initialized from the official SAM 2.1 image encoder:

```bash
python main.py train \
  --data data/SUN-SEG \
  --encoder-init checkpoints/sam2.1_hiera_base_plus.pt \
  --backbone base_plus \
  --size 448 \
  --clip-length 16 \
  --epochs 30 \
  --output runs/parallax_sunseg_best.pt
```

Key arguments:
- `--encoder-init`: path to official SAM 2.1 weights (`sam2.1_hiera_base_plus.pt` or `sam2.1_hiera_small.pt`).
- `--spatial-init`: alternatively initialize from a pretrained `model.spatial` state dict.
- `--backbone`: `base_plus` (default) or `small`.
- `--size`: input canvas size divisible by 32 (default `448`; `352` for CVC-ClinicDB).
- `--stretch`: resize directly to square instead of aspect-preserving letterboxing (used on CVC-ClinicDB & PolypGen).
- `--workers`: DataLoader workers (default `0`).

> The trainer in `main.py` optimizes the joint segmentation, background reference, focused BCE, and real DIS + synthetic correspondence losses (`parallax/losses.py`, `parallax/correspondence_loss.py`, `parallax/motion.py`), selecting the best checkpoint by validation frame-mean Dice.

---

## 📝 Citation

If you find **Parallax** useful for your research, please cite our paper:

```bibtex
@article{zhang2026parallax,
  title   = {Parallax: Streaming Polyp Segmentation via Spatial and Temporal References},
  author  = {Zhang, Yuyan and Zhang, Lei and Li, Maozhe and Du, Bowen and Feng, Yangqin and Zhang, Xu and Wang, Yan},
  journal = {arXiv preprint arXiv:2612.04845},
  year    = {2026}
}
```

## 🙏 Acknowledgements

The Hiera backbone in `parallax/hiera/` is adapted from Meta's [SAM 2](https://github.com/facebookresearch/sam2) (see [`parallax/hiera/LICENSE`](parallax/hiera/LICENSE) and [`parallax/hiera/NOTICE`](parallax/hiera/NOTICE)).

## 📄 License

This project is released under the [MIT License](LICENSE), except for `parallax/hiera/` which remains under the Apache-2.0 License.
