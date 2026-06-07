# Noise Robustness Control Dataset

A procedurally generated synthetic image dataset for controlled experiments on
the effect of Gaussian noise on image classifier robustness and generalisation.

---

## Overview

This repository provides a complete pipeline for generating a **controlled
synthetic dataset** that isolates noise level as the sole independent variable
across three training conditions. All other factors — image size, class
distribution, shape generation procedure, random seed, and number of samples —
are held fixed by construction.

The dataset is designed to evaluate the following claim empirically:

> *Moderate Gaussian noise added to training images can improve robustness and
> generalisation, while excessive noise degrades performance.*

By training separate classifiers on `train_clean`, `train_noise_low`, and
`train_noise_high`, then evaluating all three on a shared test battery, any
differences in generalisation can be attributed directly to noise level.

---

## Experimental Design

### Controlled Variables (identical across all splits)

| Property | Value |
|---|---|
| Image size | 64 × 64 px, grayscale |
| Background | Black (pixel value 0) |
| Foreground | White geometric shapes (pixel value 255) |
| Classes | circle, square, triangle, pentagon |
| Train images per class | 1 000 |
| Test images per class | 200 |
| Shape circumradius range | 12 – 22 px |
| Random seed | 42 |

### Independent Variable

| Split | Gaussian noise σ |
|---|---|
| `train_clean` | 0.0 (none) |
| `train_noise_low` | 0.1 |
| `train_noise_high` | 0.4 |

All three training splits are derived from the **same set of base images**.
The only transformation applied is noise — preserving position, size, and
shape identity across conditions.

### Generalisation Test Battery

| Split | Perturbation | Tests |
|---|---|---|
| `test_clean` | None | In-distribution accuracy |
| `test_noise` | Gaussian σ = 0.2 | Noise robustness |
| `test_shifted` | Random translation ±10 px | Position invariance |
| `test_rotated` | Random rotation ±45° | Orientation invariance |

All four test splits are derived from the same set of base test images, so
performance differences across splits reflect the model's invariance
properties, not differences in image difficulty.

---

## Dataset Structure

```
datasets/
├── train_clean/
│   ├── circle/          # 1 000 × 64×64 PNG images
│   ├── square/
│   ├── triangle/
│   └── pentagon/
├── train_noise_low/     # σ = 0.1 Gaussian noise
│   └── …
├── train_noise_high/    # σ = 0.4 Gaussian noise
│   └── …
├── test_clean/
│   ├── circle/          # 200 × 64×64 PNG images
│   └── …
├── test_noise/          # σ = 0.2 Gaussian noise
│   └── …
├── test_shifted/        # random translation ±10 px
│   └── …
└── test_rotated/        # random rotation ±45°
    └── …
```

Total: **15 200 images** (~60 MB).

> `datasets/` is listed in `.gitignore`. Re-generate it locally with
> `uv run python generate_dataset.py`.

---

## Example Images

`examples/` contains 4 × 4 grids (one row per class, four example columns):

| File | Split | Description |
|---|---|---|
| `clean_examples.png` | `train_clean` | Raw shapes, no noise |
| `low_noise_examples.png` | `train_noise_low` | Light noise (σ = 0.1) |
| `high_noise_examples.png` | `train_noise_high` | Heavy noise (σ = 0.4) |
| `shifted_examples.png` | `test_shifted` | Shapes randomly translated |
| `rotated_examples.png` | `test_rotated` | Shapes randomly rotated |

### Clean

![clean examples](examples/clean_examples.png)

### Low noise (σ = 0.1)

![low noise examples](examples/low_noise_examples.png)

### High noise (σ = 0.4)

![high noise examples](examples/high_noise_examples.png)

### Shifted (±10 px)

![shifted examples](examples/shifted_examples.png)

### Rotated (±45°)

![rotated examples](examples/rotated_examples.png)

---

## Installation

Requires Python ≥ 3.10 and uv.

```bash
git clone <repo-url>
cd noise-robustness-control-dataset
uv sync
```

---

## Usage

### Generate all datasets (default configuration)

```bash
uv run python generate_dataset.py
```

### Use the API directly

```python
from pathlib import Path
from src.dataset_generator import DatasetConfig, generate_all_datasets
from src.examples import save_example_grids

config = DatasetConfig(
    train_count=500,
    test_count=100,
    sigma_low=0.05,
    sigma_high=0.3,
    seed=0,
    output_dir=Path("my_datasets"),
)
generate_all_datasets(config)
save_example_grids(config, Path("my_examples"))
```


## References

- Bishop, C. M. (1995). Training with noise is equivalent to Tikhonov
  regularization. *Neural Computation*, 7(1), 108–116.

- Vincent, P., Larochelle, H., Bengio, Y., & Manzagol, P.-A. (2008).
  Extracting and composing robust features with denoising autoencoders. In
  *Proceedings of the 25th International Conference on Machine Learning*
  (pp. 1096–1103). ACM.
