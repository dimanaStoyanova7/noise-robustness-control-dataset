"""Generate example image grids from the saved dataset splits."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .dataset_generator import CLASSES, DatasetConfig


def _create_grid(
    images: list[np.ndarray],
    nrows: int,
    ncols: int,
    img_size: int,
    padding: int = 2,
) -> Image.Image:
    """Arrange *images* into a padded grid.

    Args:
        images: Flat list of uint8 arrays, filled row-by-row left to right.
        nrows: Number of rows.
        ncols: Number of columns.
        img_size: Width and height of each cell in pixels.
        padding: Gap between cells (and around the border) in pixels.

    Returns:
        PIL Image in mode ``"L"``.
    """
    grid_w = ncols * img_size + (ncols + 1) * padding
    grid_h = nrows * img_size + (nrows + 1) * padding
    grid = Image.new("L", (grid_w, grid_h), color=40)

    for idx, arr in enumerate(images[: nrows * ncols]):
        row = idx // ncols
        col = idx % ncols
        x = padding + col * (img_size + padding)
        y = padding + row * (img_size + padding)
        grid.paste(Image.fromarray(arr, mode="L"), (x, y))

    return grid


def save_example_grids(
    config: DatasetConfig,
    examples_dir: Path = Path("examples"),
    n_per_class: int = 4,
) -> None:
    """Load sample images from five splits and save them as PNG grids.

    Each grid has one row per class (circle, square, triangle, pentagon) and
    *n_per_class* columns.  The five output files are:

    * ``clean_examples.png``      — ``train_clean``
    * ``low_noise_examples.png``  — ``train_noise_low``
    * ``high_noise_examples.png`` — ``train_noise_high``
    * ``shifted_examples.png``    — ``test_shifted``
    * ``rotated_examples.png``    — ``test_rotated``

    Args:
        config: Dataset configuration used to locate ``output_dir`` and
            image size.
        examples_dir: Directory where grid images are written.
        n_per_class: Number of sample columns per class row.
    """
    examples_dir.mkdir(parents=True, exist_ok=True)

    splits: dict[str, str] = {
        "clean_examples.png":      "train_clean",
        "low_noise_examples.png":  "train_noise_low",
        "high_noise_examples.png": "train_noise_high",
        "shifted_examples.png":    "test_shifted",
        "rotated_examples.png":    "test_rotated",
    }

    print("\nSaving example grids …")
    for filename, split_name in splits.items():
        split_dir = config.output_dir / split_name
        images: list[np.ndarray] = []

        for cls in CLASSES:
            paths = sorted((split_dir / cls).glob("*.png"))[:n_per_class]
            for p in paths:
                images.append(np.array(Image.open(p).convert("L")))

        grid = _create_grid(
            images,
            nrows=len(CLASSES),
            ncols=n_per_class,
            img_size=config.img_size,
        )
        dest = examples_dir / filename
        grid.save(dest)
        print(f"  Saved {dest}")
