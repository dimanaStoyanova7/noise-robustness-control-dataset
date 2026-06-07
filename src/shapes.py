"""Drawing functions for white geometric shapes on black grayscale backgrounds."""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageDraw


def draw_circle(img_size: int, center: tuple[int, int], radius: int) -> np.ndarray:
    """Draw a white filled circle on a black background.

    Args:
        img_size: Side length of the square output image in pixels.
        center: ``(x, y)`` pixel coordinates of the circle centre.
        radius: Radius of the circle in pixels.

    Returns:
        Grayscale uint8 array of shape ``(img_size, img_size)``.
    """
    img = Image.new("L", (img_size, img_size), color=0)
    draw = ImageDraw.Draw(img)
    x, y = center
    draw.ellipse([x - radius, y - radius, x + radius, y + radius], fill=255)
    return np.array(img, dtype=np.uint8)


def draw_square(img_size: int, center: tuple[int, int], half_size: int) -> np.ndarray:
    """Draw a white filled axis-aligned square on a black background.

    Args:
        img_size: Side length of the square output image in pixels.
        center: ``(x, y)`` pixel coordinates of the square centre.
        half_size: Half the side length of the square in pixels.

    Returns:
        Grayscale uint8 array of shape ``(img_size, img_size)``.
    """
    img = Image.new("L", (img_size, img_size), color=0)
    draw = ImageDraw.Draw(img)
    x, y = center
    draw.rectangle(
        [x - half_size, y - half_size, x + half_size, y + half_size], fill=255
    )
    return np.array(img, dtype=np.uint8)


def draw_triangle(img_size: int, center: tuple[int, int], radius: int) -> np.ndarray:
    """Draw a white filled upward-pointing equilateral triangle on a black background.

    Vertices are placed on the circumscribed circle at 90°, 210°, and 330°.

    Args:
        img_size: Side length of the square output image in pixels.
        center: ``(x, y)`` pixel coordinates of the circumscribed circle centre.
        radius: Circumradius of the triangle in pixels.

    Returns:
        Grayscale uint8 array of shape ``(img_size, img_size)``.
    """
    img = Image.new("L", (img_size, img_size), color=0)
    draw = ImageDraw.Draw(img)
    x, y = center
    angles = [np.pi / 2 + i * 2 * np.pi / 3 for i in range(3)]
    points = [(x + radius * np.cos(a), y - radius * np.sin(a)) for a in angles]
    draw.polygon(points, fill=255)
    return np.array(img, dtype=np.uint8)


def draw_pentagon(img_size: int, center: tuple[int, int], radius: int) -> np.ndarray:
    """Draw a white filled upward-pointing regular pentagon on a black background.

    Vertices are placed on the circumscribed circle starting at 90°.

    Args:
        img_size: Side length of the square output image in pixels.
        center: ``(x, y)`` pixel coordinates of the circumscribed circle centre.
        radius: Circumradius of the pentagon in pixels.

    Returns:
        Grayscale uint8 array of shape ``(img_size, img_size)``.
    """
    img = Image.new("L", (img_size, img_size), color=0)
    draw = ImageDraw.Draw(img)
    x, y = center
    angles = [np.pi / 2 + i * 2 * np.pi / 5 for i in range(5)]
    points = [(x + radius * np.cos(a), y - radius * np.sin(a)) for a in angles]
    draw.polygon(points, fill=255)
    return np.array(img, dtype=np.uint8)
