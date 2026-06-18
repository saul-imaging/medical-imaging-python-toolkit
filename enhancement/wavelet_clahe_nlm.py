#!/usr/bin/env python3
"""Wavelet, CLAHE, and non-local means enhancement for grayscale images."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pywt
from skimage.restoration import denoise_nl_means, estimate_sigma


def _to_unit_float(image: np.ndarray) -> np.ndarray:
    if image.ndim == 3:
        image = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    image = image.astype(np.float32)
    if image.max() > 1.0:
        image /= 255.0
    return np.clip(image, 0.0, 1.0)


def enhance_image(
    image: np.ndarray,
    *,
    wavelet: str = "haar",
    clip_limit: float = 1.2,
    tile_grid_size: tuple[int, int] = (16, 16),
) -> np.ndarray:
    img = _to_unit_float(image)
    ll1, (lh1, hl1, hh1) = pywt.dwt2(img, wavelet)

    sigma = estimate_sigma(img, channel_axis=None)
    threshold = sigma * np.sqrt(2 * np.log(img.size))
    lh1_t = pywt.threshold(lh1, threshold, mode="soft")
    hl1_t = pywt.threshold(hl1, threshold, mode="soft")
    hh1_t = pywt.threshold(hh1, threshold, mode="soft")

    mad = np.median(np.abs(ll1 - np.median(ll1)))
    sigma_robust = 1.4826 * mad
    ll1_denoised = denoise_nl_means(
        ll1,
        h=max(1e-6, 0.8 * sigma_robust),
        fast_mode=False,
        patch_size=7,
        patch_distance=11,
        channel_axis=None,
    )

    clahe = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=tile_grid_size,
    )
    ll1_clahe = clahe.apply((np.clip(ll1_denoised, 0, 1) * 255).astype(np.uint8))
    ll1_clahe = ll1_clahe.astype(np.float32) / 255.0

    reconstructed = pywt.idwt2((ll1_clahe, (lh1_t, hl1_t, hh1_t)), wavelet)
    reconstructed = np.clip(reconstructed, 0.0, 1.0)

    final = clahe.apply((reconstructed * 255).astype(np.uint8))
    return final


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Enhance a grayscale-compatible image with wavelets, CLAHE, and NLM."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--clip-limit", type=float, default=1.2)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image = cv2.imread(str(args.input), cv2.IMREAD_UNCHANGED)
    if image is None:
        raise FileNotFoundError(f"Could not read image: {args.input}")

    enhanced = enhance_image(image, clip_limit=args.clip_limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(args.output), enhanced)
    print(f"Saved enhanced image to {args.output}")


if __name__ == "__main__":
    main()

