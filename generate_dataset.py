#!/usr/bin/env python3
"""Generate the noise-robustness control dataset.

Configuration
-------------
Edit the constants in the CONFIGURATION block below to customise image
counts, noise levels, and other generation parameters before running::

    uv run python generate_dataset.py
"""

from __future__ import annotations

from pathlib import Path

from src.dataset_generator import DatasetConfig, generate_all_datasets
from src.examples import save_example_grids

IMG_SIZE     = 64       # Image width and height in pixels
TRAIN_COUNT  = 1000     # Images per class for each training split
TEST_COUNT   = 200      # Images per class for each test split
SIGMA_LOW    = 0.1      # Gaussian σ for train_noise_low
SIGMA_HIGH   = 0.4      # Gaussian σ for train_noise_high
SIGMA_TEST   = 0.2      # Gaussian σ for test_noise
MAX_SHIFT    = 10       # Max pixel translation for test_shifted
MAX_ROTATION = 45.0     # Max rotation (degrees) for test_rotated
RANDOM_SEED  = 42       # Master seed — guarantees reproducibility
OUTPUT_DIR   = "datasets"
EXAMPLES_DIR = "examples"
# ============================================================


def main() -> None:
    config = DatasetConfig(
        img_size=IMG_SIZE,
        train_count=TRAIN_COUNT,
        test_count=TEST_COUNT,
        sigma_low=SIGMA_LOW,
        sigma_high=SIGMA_HIGH,
        sigma_test=SIGMA_TEST,
        max_shift=MAX_SHIFT,
        max_rotation=MAX_ROTATION,
        seed=RANDOM_SEED,
        output_dir=Path(OUTPUT_DIR),
    )

    generate_all_datasets(config)
    save_example_grids(config, Path(EXAMPLES_DIR))


if __name__ == "__main__":
    main()
