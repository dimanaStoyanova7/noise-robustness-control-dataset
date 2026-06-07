"""Spatial transformation functions for grayscale images."""

from __future__ import annotations

import numpy as np
from PIL import Image


def apply_random_shift(
    image: np.ndarray,
    max_shift: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Translate an image by a random amount, filling new pixels with black.

    The shift is sampled independently for x and y from the discrete uniform
    distribution over ``[-max_shift, max_shift]``.

    Args:
        image: Input uint8 array.
        max_shift: Maximum translation magnitude in pixels.
        rng: NumPy :class:`~numpy.random.Generator` used for sampling.

    Returns:
        Translated uint8 array with the same shape as *image*.
    """
    dx = int(rng.integers(-max_shift, max_shift + 1))
    dy = int(rng.integers(-max_shift, max_shift + 1))
    pil_img = Image.fromarray(image)
    # AFFINE data (a,b,c,d,e,f): output(x,y) <- input(ax+by+c, dx+ey+f)
    # To shift content right by dx: output(x,y) = input(x-dx, y-dy)
    shifted = pil_img.transform(
        pil_img.size,
        Image.Transform.AFFINE,
        data=(1, 0, -dx, 0, 1, -dy),
        fillcolor=0,
    )
    return np.array(shifted, dtype=np.uint8)


def apply_random_rotation(
    image: np.ndarray,
    max_angle: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Rotate an image by a random angle, filling new pixels with black.

    The angle is sampled uniformly from ``[-max_angle, max_angle]`` degrees.
    Positive angles rotate counter-clockwise (PIL convention).

    Args:
        image: Input uint8 array.
        max_angle: Maximum rotation magnitude in degrees.
        rng: NumPy :class:`~numpy.random.Generator` used for sampling.

    Returns:
        Rotated uint8 array with the same shape as *image*.
    """
    angle = float(rng.uniform(-max_angle, max_angle))
    pil_img = Image.fromarray(image)
    rotated = pil_img.rotate(angle, fillcolor=0, expand=False)
    return np.array(rotated, dtype=np.uint8)
