"""GFPGAN face restoration wrapper.

This module provides a lightweight, reusable wrapper around GFPGAN for
face restoration. It focuses only on model loading and inference plumbing,
without any installation or CLI/runtime orchestration logic.
"""

from __future__ import annotations

from typing import Optional

import numpy as np


class FaceRestorer:
    """Clean wrapper for GFPGAN-based face restoration.

    Parameters
    ----------
    model_path:
        Filesystem path to the GFPGAN model weights.
    device:
        Torch device string (for example: ``"cuda"`` or ``"cpu"``).
    """

    def __init__(self, model_path: str, device: str = "cuda") -> None:
        self.model_path = model_path
        self.device = device
        self._restorer: Optional["GFPGANer"] = None

        # Safe model loading: defer all dependency assumptions to runtime,
        # and raise a clean, actionable error if something goes wrong.
        try:
            from gfpgan import GFPGANer

            self._restorer = GFPGANer(
                model_path=self.model_path,
                upscale=1,
                arch="clean",
                channel_multiplier=2,
                bg_upsampler=None,
                device=self.device,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to initialize GFPGAN model from '{self.model_path}': {exc}"
            ) from exc

    def restore(self, img: np.ndarray) -> np.ndarray:
        """Restore faces in a BGR NumPy image using GFPGAN.

        Parameters
        ----------
        img:
            Input image as a NumPy array in BGR channel order.

        Returns
        -------
        np.ndarray
            Restored image as a NumPy array in BGR channel order.
        """
        if self._restorer is None:
            raise RuntimeError("GFPGAN model is not initialized.")

        if not isinstance(img, np.ndarray):
            raise TypeError("Input 'img' must be a NumPy ndarray.")
        if img.ndim != 3 or img.shape[2] != 3:
            raise ValueError("Input 'img' must have shape (H, W, 3) in BGR format.")

        # Ensure contiguous uint8 BGR input, which is what GFPGAN expects
        # for OpenCV-style images.
        if img.dtype != np.uint8:
            working_img = np.clip(img, 0, 255).astype(np.uint8)
        else:
            working_img = img
        working_img = np.ascontiguousarray(working_img)

        try:
            # GFPGANer.enhance returns:
            # (cropped_faces, restored_faces, restored_img)
            _, _, restored_img = self._restorer.enhance(
                working_img,
                has_aligned=False,
                only_center_face=False,
                paste_back=True,
            )
        except Exception as exc:
            raise RuntimeError(f"Face restoration failed: {exc}") from exc

        if restored_img is None:
            raise RuntimeError("GFPGAN returned no restored image.")

        return restored_img
