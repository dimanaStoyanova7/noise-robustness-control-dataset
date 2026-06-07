"""Procedural generation of all dataset splits."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from .noise import add_gaussian_noise
from .shapes import draw_circle, draw_pentagon, draw_square, draw_triangle
from .transforms import apply_random_rotation, apply_random_shift


CLASSES: list[str] = ["circle", "square", "triangle", "pentagon"]

_DRAW_FNS: dict[str, Callable[[int, tuple[int, int], int], np.ndarray]] = {
    "circle": draw_circle,
    "square": draw_square,
    "triangle": draw_triangle,
    "pentagon": draw_pentagon,
}


@dataclass
class DatasetConfig:
    """All parameters governing dataset generation.

    Attributes:
        img_size: Width and height of each image in pixels.
        train_count: Number of images per class in each training split.
        test_count: Number of images per class in each test split.
        sigma_low: Gaussian noise σ applied to ``train_noise_low``.
        sigma_high: Gaussian noise σ applied to ``train_noise_high``.
        sigma_test: Gaussian noise σ applied to ``test_noise``.
        max_shift: Maximum pixel translation for ``test_shifted``.
        max_rotation: Maximum rotation in degrees for ``test_rotated``.
        seed: Master random seed; guarantees full reproducibility.
        output_dir: Root directory where split folders are written.
        min_radius: Smallest circumradius (pixels) assigned to a shape.
        max_radius: Largest circumradius (pixels) assigned to a shape.
    """

    img_size: int = 64
    train_count: int = 1000
    test_count: int = 200
    sigma_low: float = 0.1
    sigma_high: float = 0.4
    sigma_test: float = 0.2
    max_shift: int = 10
    max_rotation: float = 45.0
    seed: int = 42
    output_dir: Path = Path("datasets")
    min_radius: int = 12
    max_radius: int = 22


def generate_shape_image(
    class_name: str,
    config: DatasetConfig,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate a single shape image with a randomly sampled size and position.

    Size and centre are drawn uniformly within the bounds set by *config*,
    with a small margin so shapes are never clipped by the image edge.

    Args:
        class_name: One of ``"circle"``, ``"square"``, ``"triangle"``,
            ``"pentagon"``.
        config: Dataset configuration supplying image size and shape bounds.
        rng: NumPy :class:`~numpy.random.Generator` used for sampling.

    Returns:
        Grayscale uint8 array of shape ``(config.img_size, config.img_size)``.
    """
    radius = int(rng.integers(config.min_radius, config.max_radius + 1))
    margin = 3
    lo = margin + radius
    hi = config.img_size - margin - radius
    cx = int(rng.integers(lo, hi + 1))
    cy = int(rng.integers(lo, hi + 1))
    return _DRAW_FNS[class_name](config.img_size, (cx, cy), radius)


def _save_image(array: np.ndarray, path: Path) -> None:
    Image.fromarray(array, mode="L").save(path)


def _save_split(
    base_images: dict[str, list[np.ndarray]],
    split_name: str,
    output_dir: Path,
    transform: Callable[[np.ndarray], np.ndarray],
) -> None:
    """Apply *transform* to every base image and write to *output_dir/split_name*."""
    split_dir = output_dir / split_name
    saved = 0
    for class_name, images in base_images.items():
        class_dir = split_dir / class_name
        class_dir.mkdir(parents=True, exist_ok=True)
        for i, img in enumerate(images):
            _save_image(transform(img), class_dir / f"{i:05d}.png")
            saved += 1
    print(f"  [{split_name}] {saved} images")


def generate_all_datasets(config: DatasetConfig) -> None:
    """Generate and save every dataset split defined in *config*.

    Seven splits are produced:

    Training (all derived from the **same** base images):
        ``train_clean``, ``train_noise_low``, ``train_noise_high``

    Test (all derived from the **same** base images):
        ``test_clean``, ``test_noise``, ``test_shifted``, ``test_rotated``

    Separate child seeds are used for shape generation, noise, and spatial
    transforms so that each concern is independently reproducible even if the
    others change.

    Args:
        config: Dataset configuration.
    """
    # Separate generators per concern for independent reproducibility
    shape_train_rng = np.random.default_rng(config.seed)
    shape_test_rng  = np.random.default_rng(config.seed + 1)
    noise_rng       = np.random.default_rng(config.seed + 2)
    transform_rng   = np.random.default_rng(config.seed + 3)

    print("Generating base training images …")
    train_base: dict[str, list[np.ndarray]] = {
        cls: [
            generate_shape_image(cls, config, shape_train_rng)
            for _ in range(config.train_count)
        ]
        for cls in CLASSES
    }

    print("Generating base test images …")
    test_base: dict[str, list[np.ndarray]] = {
        cls: [
            generate_shape_image(cls, config, shape_test_rng)
            for _ in range(config.test_count)
        ]
        for cls in CLASSES
    }

    print("\nSaving training splits …")
    _save_split(train_base, "train_clean", config.output_dir, lambda img: img)
    _save_split(
        train_base, "train_noise_low", config.output_dir,
        lambda img: add_gaussian_noise(img, config.sigma_low, noise_rng),
    )
    _save_split(
        train_base, "train_noise_high", config.output_dir,
        lambda img: add_gaussian_noise(img, config.sigma_high, noise_rng),
    )

    print("\nSaving test splits …")
    _save_split(test_base, "test_clean", config.output_dir, lambda img: img)
    _save_split(
        test_base, "test_noise", config.output_dir,
        lambda img: add_gaussian_noise(img, config.sigma_test, noise_rng),
    )
    _save_split(
        test_base, "test_shifted", config.output_dir,
        lambda img: apply_random_shift(img, config.max_shift, transform_rng),
    )
    _save_split(
        test_base, "test_rotated", config.output_dir,
        lambda img: apply_random_rotation(img, config.max_rotation, transform_rng),
    )

    total = (config.train_count * len(CLASSES) * 3) + (config.test_count * len(CLASSES) * 4)
    print(f"\nDone — {total:,} images written to {config.output_dir}/")
