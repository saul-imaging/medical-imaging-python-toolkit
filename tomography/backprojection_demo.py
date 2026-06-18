#!/usr/bin/env python3
"""Synthetic parallel-beam projection and backprojection demo."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from skimage import transform


def make_synthetic_phantom(size: int = 256) -> np.ndarray:
    center = size // 2
    y, x = np.ogrid[:size, :size]

    head = (x - center) ** 2 + (y - (center - 50)) ** 2 < 40**2
    body = (
        (x > center - 30)
        & (x < center + 30)
        & (y > center + 45)
        & (y < center + 120)
    )

    phantom = np.zeros((size, size), dtype=float)
    phantom[head] = 1.0
    phantom[body] = 1.0
    return phantom


def project(phantom: np.ndarray, angles: np.ndarray) -> np.ndarray:
    projections = np.zeros((angles.size, phantom.shape[1]), dtype=float)

    for index, angle in enumerate(angles):
        rotated = transform.rotate(
            phantom, angle, resize=False, preserve_range=True
        )
        projections[index, :] = np.sum(rotated, axis=0)

    return projections


def backproject(projections: np.ndarray, angles: np.ndarray, size: int) -> np.ndarray:
    reconstruction = np.zeros((size, size), dtype=float)

    for projection, angle in zip(projections, angles):
        back_projection = np.tile(projection, (size, 1))
        rotated = transform.rotate(
            back_projection, -angle, resize=False, preserve_range=True
        )
        reconstruction += rotated

    reconstruction /= max(1, angles.size)
    reconstruction -= reconstruction.min()
    max_value = reconstruction.max()
    if max_value > 0:
        reconstruction /= max_value
    return reconstruction


def run(size: int, number_of_angles: int, output: Path) -> None:
    phantom = make_synthetic_phantom(size)
    angles = np.linspace(0, 180, number_of_angles, endpoint=False)
    projections = project(phantom, angles)
    reconstruction = backproject(projections, angles, size)
    error = np.abs(phantom - reconstruction)

    output.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes[0, 0].imshow(phantom, cmap="gray")
    axes[0, 0].set_title("Synthetic phantom")
    axes[0, 1].imshow(projections, cmap="magma", aspect="auto")
    axes[0, 1].set_title("Projection sinogram")
    axes[1, 0].imshow(reconstruction, cmap="gray")
    axes[1, 0].set_title(f"Backprojection ({number_of_angles} angles)")
    axes[1, 1].imshow(error, cmap="hot")
    axes[1, 1].set_title(f"Absolute error, RMS={np.sqrt(np.mean(error**2)):.4f}")

    for axis in axes.ravel():
        axis.axis("off")

    fig.tight_layout()
    fig.savefig(output, dpi=150, bbox_inches="tight")
    print(f"Saved demo figure to {output}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run a synthetic tomography backprojection demo."
    )
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--angles", type=int, default=36)
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("examples/backprojection_demo.png"),
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.size, args.angles, args.output)

