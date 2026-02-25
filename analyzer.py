"""Lightweight image analysis utilities for adaptive restoration routing.

This module provides reusable, OpenCV-based image analysis helpers that can
be used to route restoration pipelines without introducing heavy dependencies.
"""

from __future__ import annotations

import cv2
import numpy as np


def _validate_image(img: np.ndarray) -> np.ndarray:
    """Validate image input and return it unchanged.

    Args:
        img: Input image as a NumPy array.

    Returns:
        The validated image array.

    Raises:
        ValueError: If the input is not a valid 2D/3D image array.
    """
    if not isinstance(img, np.ndarray):
        raise ValueError("Invalid image input: expected a numpy.ndarray.")

    if img.ndim not in (2, 3):
        raise ValueError("Invalid image input: expected a 2D or 3D image array.")

    if img.size == 0:
        raise ValueError("Invalid image input: image array must be non-empty.")

    if img.ndim == 3 and img.shape[2] not in (1, 3, 4):
        raise ValueError(
            "Invalid image input: 3D image must have 1, 3, or 4 channels."
        )

    return img


def _to_grayscale(img: np.ndarray) -> np.ndarray:
    """Convert an image to grayscale.

    Args:
        img: Input image as a validated NumPy array.

    Returns:
        A grayscale image.
    """
    if img.ndim == 2:
        return img

    if img.shape[2] == 1:
        return img[:, :, 0]

    if img.shape[2] == 3:
        return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return cv2.cvtColor(img, cv2.COLOR_BGRA2GRAY)


def detect_faces(img: np.ndarray) -> bool:
    """Detect whether at least one frontal face is present in the image.

    Uses OpenCV's Haar Cascade frontal face detector loaded from
    ``cv2.data.haarcascades``.

    Args:
        img: Input image as a NumPy array.

    Returns:
        True if one or more faces are detected, otherwise False.

    Raises:
        ValueError: If ``img`` is not a valid image input.
    """
    validated = _validate_image(img)
    gray = _to_grayscale(validated)

    cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
    face_cascade = cv2.CascadeClassifier(cascade_path)

    if face_cascade.empty():
        raise ValueError("Failed to load Haar cascade model for frontal face detection.")

    faces = face_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(30, 30),
    )
    return len(faces) > 0


def estimate_blur(img: np.ndarray) -> float:
    """Estimate image sharpness using the Variance of Laplacian method.

    Lower values generally indicate blurrier images.

    Args:
        img: Input image as a NumPy array.

    Returns:
        Blur score as a float.

    Raises:
        ValueError: If ``img`` is not a valid image input.
    """
    validated = _validate_image(img)
    gray = _to_grayscale(validated)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def is_grayscale(img: np.ndarray) -> bool:
    """Heuristically determine if an image has negligible color variation.

    For multi-channel images, this compares per-pixel channel differences and
    treats the image as grayscale when average inter-channel differences are
    very small.

    Args:
        img: Input image as a NumPy array.

    Returns:
        True if the image likely has no meaningful color variation, else False.

    Raises:
        ValueError: If ``img`` is not a valid image input.
    """
    validated = _validate_image(img)

    if validated.ndim == 2:
        return True

    if validated.shape[2] == 1:
        return True

    bgr = validated[:, :, :3].astype(np.int16)
    b = bgr[:, :, 0]
    g = bgr[:, :, 1]
    r = bgr[:, :, 2]

    mean_diff_bg = float(np.mean(np.abs(b - g)))
    mean_diff_br = float(np.mean(np.abs(b - r)))
    mean_diff_gr = float(np.mean(np.abs(g - r)))

    threshold = 3.0
    return (
        mean_diff_bg < threshold
        and mean_diff_br < threshold
        and mean_diff_gr < threshold
    )


def is_low_resolution(img: np.ndarray, threshold: int = 720) -> bool:
    """Determine whether image width is below a given resolution threshold.

    Args:
        img: Input image as a NumPy array.
        threshold: Width threshold in pixels. Images narrower than this value
            are considered low-resolution.

    Returns:
        True if image width is less than ``threshold``, else False.

    Raises:
        ValueError: If ``img`` is invalid or ``threshold`` is not positive.
    """
    validated = _validate_image(img)

    if not isinstance(threshold, int) or threshold <= 0:
        raise ValueError("threshold must be a positive integer.")

    width = validated.shape[1]
    return width < threshold


def analyze_image(img: np.ndarray) -> dict:
    """Run all lightweight analysis checks and return routing features.

    Args:
        img: Input image as a NumPy array.

    Returns:
        Dictionary with analysis signals:
            {
                "has_face": bool,
                "blur_score": float,
                "is_grayscale": bool,
                "is_low_resolution": bool,
            }

    Raises:
        ValueError: If ``img`` is not a valid image input.
    """
    validated = _validate_image(img)
    return {
        "has_face": detect_faces(validated),
        "blur_score": estimate_blur(validated),
        "is_grayscale": is_grayscale(validated),
        "is_low_resolution": is_low_resolution(validated),
    }
