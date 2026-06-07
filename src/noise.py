"""Noise injection functions for grayscale images."""

from __future__ import annotations

import numpy as np


def add_gaussian_noise(
    image: np.ndarray,
    sigma: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Add zero-mean Gaussian noise to a grayscale image.

    The image is temporarily normalised to ``[0, 1]`` before noise is added,
    then clipped back to that range and converted to uint8.

    Args:
        image: Input uint8 array with pixel values in ``[0, 255]``.
        sigma: Standard deviation of the noise expressed on the ``[0, 1]``
            scale (e.g. ``0.1`` ≈ 25 grey levels of a 255-level image).
        rng: NumPy :class:`~numpy.random.Generator` used for sampling.

    Returns:
        Noisy uint8 array with the same shape as *image*.
    """
    img_float = image.astype(np.float32) / 255.0
    noise = rng.normal(loc=0.0, scale=sigma, size=img_float.shape).astype(np.float32)
    noisy = np.clip(img_float + noise, 0.0, 1.0)
    return (noisy * 255.0).astype(np.uint8)
