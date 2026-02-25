"""Image quality metrics utilities for Restorer-Pro.

This module provides lightweight helpers to compute common restoration
quality metrics between two images.
"""

from __future__ import annotations

import cv2
import numpy as np
from skimage.metrics import structural_similarity


def _prepare_images(img1: np.ndarray, img2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validate and normalize two images to float32 in the range [0, 1].

    Args:
        img1: First input image as a NumPy array.
        img2: Second input image as a NumPy array.

    Returns:
        A tuple of normalized images as float32 arrays.

    Raises:
        ValueError: If image shapes do not match.
    """
    if img1.shape != img2.shape:
        raise ValueError(f"Shape mismatch: img1 has shape {img1.shape}, img2 has shape {img2.shape}")

    img1 = img1.astype(np.float32)
    img2 = img2.astype(np.float32)

    img1 = cv2.normalize(img1, None, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    img2 = cv2.normalize(img2, None, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)

    return img1, img2


def compute_psnr(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute Peak Signal-to-Noise Ratio (PSNR) between two images.

    The input images are validated, converted to float32, and normalized
    to the [0, 1] range before PSNR is computed.

    Args:
        img1: Reference image as a NumPy array.
        img2: Restored/reconstructed image as a NumPy array.

    Returns:
        PSNR value as a float. Returns ``float("inf")`` when images are identical.

    Raises:
        ValueError: If image shapes do not match.
    """
    img1, img2 = _prepare_images(img1, img2)

    mse = np.mean((img1 - img2) ** 2, dtype=np.float32)
    if mse == 0:
        return float("inf")

    psnr = 20.0 * np.log10(1.0 / np.sqrt(mse))
    return float(psnr)


def compute_ssim(img1: np.ndarray, img2: np.ndarray) -> float:
    """Compute Structural Similarity Index (SSIM) between two images.

    The input images are validated, converted to float32, and normalized
    to the [0, 1] range before SSIM is computed.

    Args:
        img1: Reference image as a NumPy array.
        img2: Restored/reconstructed image as a NumPy array.

    Returns:
        SSIM score as a float in the typical range [-1, 1].

    Raises:
        ValueError: If image shapes do not match.
    """
    img1, img2 = _prepare_images(img1, img2)

    if img1.ndim == 3:
        score = structural_similarity(img1, img2, channel_axis=-1, data_range=1.0)
    else:
        score = structural_similarity(img1, img2, data_range=1.0)

    return float(score)
