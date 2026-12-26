# AI-Powered Old Photo Restoration System

**Restore Memories with Deep Learning**

A modular, research-oriented Python application for restoring degraded, noisy, compressed, and low-resolution photographs using pretrained **Restormer** and **Real-ESRGAN** deep-learning models, served through a clean **Gradio** web interface.

---

## Project Overview

Historical and scanned photographs frequently suffer from sensor noise, compression artifacts, motion/optical blur, and low spatial resolution. This project integrates two complementary pretrained restoration architectures—**Restormer** (for real-image denoising at native resolution) and **Real-ESRGAN** (for general enhancement and super-resolution)—into a unified, reproducible application with strict input validation, lazy model caching, separated timing instrumentation, and reference-gated quantitative evaluation (PSNR / SSIM).

## Objectives

- Provide an accessible, responsive interface to restore uploaded photographs (`JPG`, `JPEG`, `PNG`, `WEBP`) using pretrained weights only (no training from scratch).
- Enforce strict local checkpoint loading from `checkpoints/` without silent model substitution, random weights, or automatic weight downloads.
- Separate model loading time from inference execution time for accurate performance benchmarking.
- Support optional full-reference quantitative evaluation (PSNR and SSIM) strictly when a valid, dimension-matched clean reference image is supplied.
- Isolate model architectures cleanly in pure PyTorch to prevent dependency conflicts (such as `basicsr` / `torchvision` / `NumPy` mismatches) on Windows.

## Features

- **Image Upload & Preview:** Supports `JPG`, `JPEG`, `PNG`, and `WEBP` with EXIF orientation normalization and format/integrity validation.
- **Dual Pretrained Models:**
  - **Restormer (`real_denoising.pth`):** Real-image denoising preserving exact input dimensions.
  - **Real-ESRGAN (`RealESRGAN_x4plus.pth`):** General enhancement and super-resolution with configurable output scaling (`1.0x`–`4.0x`) and overlap-padded tiled inference (`0` / `128` / `256` / `400` / `512` px).
- **Visual Comparison:** Displays original and restored images side by side, generates a labeled comparison composite, and provides an interactive slider when supported by the installed Gradio version.
- **Safe Output Export:** Saves restored PNGs in `outputs/` with sanitized, timestamped filenames so uploaded originals are never overwritten.
- **Hardware & Memory Resilience:** Detects CUDA automatically with CPU fallback, lazily caches loaded models across runs, and handles missing checkpoints or OOM errors gracefully.
- **Reference-Gated Evaluation:** Computes PSNR and SSIM only when a clean reference image matching the restored output dimensions is explicitly supplied.

## Architecture

```text
AI-Photo-Restoration/
├── app/
│   ├── __init__.py
│   └── app.py                  # RestorationService orchestration & Gradio UI
├── models/
│   ├── __init__.py
│   ├── base.py                 # Device detection, lazy caching, timing & OOM handling
│   ├── restormer_model.py      # Official Restormer architecture & denoising wrapper
│   └── realesrgan_model.py     # Official RRDBNet architecture & tiled SR wrapper
├── preprocessing/
│   ├── __init__.py
│   └── image_processing.py     # Validation, RGB/tensor conversion, comparison & safe I/O
├── evaluation/
│   ├── __init__.py
│   └── metrics.py              # Reusable PSNR and SSIM with reference validation
├── checkpoints/                # Local pretrained weights (place .pth files here)
│   ├── real_denoising.pth
│   └── RealESRGAN_x4plus.pth
├── outputs/                    # Saved restored photographs (non-overwriting)
├── Images/                     # Sample comparisons & evaluation chart for README
├── assets/                     # Static visual assets
├── experiments/
│   └── results/                # Research outputs and logs
├── tests/                      # Automated unit tests
├── requirements.txt
├── README.md
├── .gitignore
└── run.py                      # CLI entrypoint
```

## Technologies Used

- **Python 3.10+** (verified on Python 3.11)
- **PyTorch** (`torch.nn`, `torch.inference_mode`, CUDA/CPU execution)
- **OpenCV (`opencv-python`)** & **Pillow (`PIL`)** for image decoding, resizing, and color normalization
- **NumPy** & **SciPy** for vectorized preprocessing and Wang et al. (2004) SSIM / PSNR computation
- **Gradio** for the interactive web dashboard
- **Pytest** for unit testing

## Pretrained Model Descriptions

| Model | Architecture | Checkpoint File | Purpose | Output Dimensions |
| --- | --- | --- | --- | --- |
| **Restormer** | `Restormer` (`dim=48`, `num_blocks=[4,6,6,8]`, `heads=[1,2,4,8]`, `BiasFree` LayerNorm) | `checkpoints/real_denoising.pth` | Real-image denoising | Preserves original `W × H` |
| **Real-ESRGAN** | `RRDBNet` (`23` RRDB blocks, `num_feat=64`, `num_grow_ch=32`, `scale=4`) | `checkpoints/RealESRGAN_x4plus.pth` | General enhancement & super-resolution | Configurable `1.0x`–`4.0x` |

> **Scope Note:** Neither `real_denoising.pth` nor `RealESRGAN_x4plus.pth` is a dedicated scratch-inpainting or black-and-white colorization model. The application explicitly avoids claiming those capabilities.

### Dependency Isolation Design

Traditional `realesrgan` and `restormer` setups frequently conflict through `basicsr` (which references deprecated `torchvision.transforms.functional_tensor` APIs on PyTorch 2.x and pins older `numpy` versions). This project implements both `RRDBNet` and `Restormer` directly in pure PyTorch with matching parameter names, keeping both models compatible in a single environment without modifying NumPy or installing conflicting `basicsr` forks.

## Installation (Windows)

### 1. Create and Activate a Virtual Environment (Recommended)

In **PowerShell**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

Or in **Command Prompt (`cmd.exe`)**:

```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

### 2. Install Dependencies

If you already have a working PyTorch installation (CPU or CUDA) you want to keep, install the remaining packages without downgrading NumPy/PyTorch, or install everything from `requirements.txt`:

```powershell
pip install -r requirements.txt
```

*(Optional — CUDA GPU support on Windows)*: If you have an NVIDIA GPU and need CUDA-enabled PyTorch, install the matching CUDA wheel from [pytorch.org](https://pytorch.org/get-started/locally/) before or after `pip install -r requirements.txt`.

### 3. Place Pretrained Checkpoints Manually

The application **does not download weights automatically**. Place the two official checkpoint files in `checkpoints/`:

```text
checkpoints/
├── real_denoising.pth
└── RealESRGAN_x4plus.pth
```

- `real_denoising.pth`: Official Restormer real-image denoising checkpoint (`RealDenoising_Restormer.yml` configuration).
- `RealESRGAN_x4plus.pth`: Official Real-ESRGAN x4plus RRDBNet checkpoint.

Note: The Gradio interface still starts cleanly if checkpoints are not yet placed, and will display a clear status message until the weights are added.

## Running Instructions

### Launch the Web Application

```powershell
python run.py
```

Optional CLI arguments:

```powershell
python run.py --host 127.0.0.1 --port 7860
```

Open the printed local URL (default `http://127.0.0.1:7860`) in your browser.

### Run Unit Tests

```powershell
pytest -v
```

## Evaluation Methodology

- **PSNR (Peak Signal-to-Noise Ratio):** Computed in dB over `uint8` `[0, 255]` RGB channels (`10 * log10(255^2 / MSE)`).
- **SSIM (Structural Similarity Index):** Computed per RGB channel using an 11×11 Gaussian window ($\sigma = 1.5$, $K_1 = 0.01$, $K_2 = 0.03$, 5-pixel border crop) and averaged across channels.
- **Reference Guardrails:** Evaluation runs **only** when a clean reference image is provided and matches the exact dimensions `(H, W, C)` of the restored output. Metrics are never computed against unrelated or mismatched references.
- **Timing Separation:** `model_load_time_s` (one-time lazy initialization) and `inference_time_s` (forward pass only) are measured and reported separately.

## Experimental Results (Preliminary)

> **Disclaimer:** The metrics below are **preliminary results** obtained from **one reference image** under **synthetic degradation experiments** (benchmarked on an NVIDIA Tesla T4 with a `290 × 290` input). They are intended solely to document initial research observations and do **not** represent universal model performance claims across diverse real-world historical photographs.

### Synthetic Degradation Quality Comparison

| Degradation Type | Restormer PSNR (dB) | Restormer SSIM | Real-ESRGAN PSNR (dB) | Real-ESRGAN SSIM |
| --- | --- | --- | --- | --- |
| Gaussian Noise | 15.3069 | 0.3750 | 17.0821 | 0.6274 |
| Speckle Noise | 15.5355 | 0.3785 | 17.3976 | 0.6279 |
| Scratches and Dust | 15.5451 | 0.4344 | 17.7881 | 0.7407 |
| Blur and Low Resolution | 15.1834 | 0.2544 | 14.5412 | 0.2786 |

### Runtime & Memory Benchmark (Tesla T4, 290 × 290 Input)

| Metric | Restormer | Real-ESRGAN |
| --- | --- | --- |
| Average Inference Time | 282.47 ms | 551.69 ms |
| Peak GPU Memory | 898.07 MB | 746.13 MB |

### Model Performance Evaluation Chart

![Model Performance Evaluation — PSNR and SSIM Comparison](Images/Metrics.jpg)

### Visual Restoration Examples (Original vs. Restored)

> **Note on Visual Examples:** These comparisons illustrate how the pretrained checkpoints behave on degraded test images, including both strengths (noise suppression and 4× super-resolution sharpening) and boundaries (no dedicated physical tear/scratch inpainting).

#### 1. Synthetic Speckle Noise Suppression (Landscape)

![Speckle Noise Restoration Comparison](Images/image%20%281%29.webp)

*Side-by-side comparison showing speckle noise reduction and smooth surface reconstruction across sky, mountains, and water reflections.*

#### 2. Heavy Degradation & 4× Super-Resolution (290 × 290 → 1160 × 1160)

![Noisy Castle 4x Restoration Comparison](Images/image%20%282%29.webp)

*Side-by-side comparison (`290 × 290` input → `1160 × 1160` output) showing structural sharpening on severely noisy foliage and architecture, while some extreme impulse dots persist.*

#### 3. Vintage Monochrome Portrait Enhancement (240 × 240 → 960 × 960)

![Vintage Portrait 4x Restoration Comparison](Images/image%20%283%29.webp)

*Side-by-side comparison (`240 × 240` input → `960 × 960` output) demonstrating sharper facial features and cleaner tonal transitions; existing physical crease/tear lines remain visible, reflecting that neither checkpoint performs dedicated scratch inpainting.*

## Limitations

- **No Dedicated Scratch Inpainting:** Neither `real_denoising.pth` nor `RealESRGAN_x4plus.pth` is trained to inpaint large physical tears, creases, or missing photo regions.
- **No Colorization:** Monochrome or faded sepia photographs retain their tonal palette; neither model performs automatic colorization.
- **CPU Runtime Speed:** Restormer and 23-block RRDBNet are computationally heavy on CPU; CUDA acceleration is strongly recommended for high-resolution photos.
- **Preliminary Benchmark Scope:** Reported PSNR/SSIM values reflect a single reference image and synthetic degradations rather than a large-scale archival benchmark.

## Future Improvements

- Integrate a dedicated masked inpainting model (e.g., LaMa) for physical tear and scratch repair.
- Add optional face-restoration post-processing (e.g., CodeFormer / GFPGAN) with user-controlled blending.
- Add optional archival colorization models with clear toggle separation.
- Expand benchmark evaluation across standardized multi-image archival datasets and perceptual metrics (LPIPS, NIQE).
