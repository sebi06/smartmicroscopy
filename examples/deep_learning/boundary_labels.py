"""Create a boundary class only in narrow gaps between separate nuclei."""

import argparse
import math
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from PIL import Image
from scipy import ndimage


def add_close_nucleus_boundaries(
    mask: NDArray[np.generic], max_gap_pixels: int = 2
) -> NDArray[np.uint8]:
    """Return class IDs 0=background, 1=nucleus, 2=inter-nucleus gap.

    Nuclei are 8-connected components of a binary integer mask. A background
    pixel becomes boundary when its distances to the two closest distinct
    nuclei sum to at most ``max_gap_pixels + 1``. Distances are Euclidean,
    measured between pixel centers; this includes straight gaps containing
    up to ``max_gap_pixels`` background pixels. Nucleus pixels are unchanged.
    Already-connected nuclei cannot be separated from a binary mask alone.
    """
    if isinstance(max_gap_pixels, bool) or not isinstance(max_gap_pixels, int) or max_gap_pixels < 1:
        raise ValueError("max_gap_pixels must be a positive integer.")
    if mask.ndim != 2 or mask.size == 0:
        raise ValueError("Expected a nonempty 2D binary mask.")
    if not (np.issubdtype(mask.dtype, np.integer) or mask.dtype == np.bool_):
        raise ValueError("Expected integer or boolean mask values.")
    values = np.unique(mask)
    if np.any(values < 0) or np.count_nonzero(values) > 1:
        raise ValueError("Expected background 0 and at most one positive nucleus value.")

    foreground = mask > 0
    result = foreground.astype(np.uint8)
    objects, count = ndimage.label(foreground, structure=np.ones((3, 3), dtype=bool))
    if count < 2:
        return result

    distances, indices = ndimage.distance_transform_edt(~foreground, return_indices=True)
    nearest_objects = objects[tuple(indices)]
    radius = max_gap_pixels
    padded = np.pad(objects, radius)
    height, width = mask.shape

    # A background pixel is at least one pixel from any nucleus, so the
    # second nucleus must be within max_gap_pixels to satisfy the distance sum.
    for dy in range(-radius, radius + 1):
        for dx in range(-radius, radius + 1):
            distance = math.hypot(dy, dx)
            if distance == 0 or distance > radius:
                continue
            neighbors = padded[
                radius + dy : radius + dy + height,
                radius + dx : radius + dx + width,
            ]
            boundary = (
                ~foreground
                & (neighbors > 0)
                & (neighbors != nearest_objects)
                & (distances + distance <= max_gap_pixels + 1)
            )
            result[boundary] = 2

    return result


def generate_boundary_labels(
    input_dir: Path, output_dir: Path, max_gap_pixels: int = 2
) -> list[Path]:
    """Write PNG values 0/128/255 for background/nucleus/boundary.

    Internal class IDs remain 0/1/2. Refuse to overwrite originals or outputs.
    """
    if input_dir.resolve() == output_dir.resolve():
        raise ValueError("Use a separate output directory to preserve the original labels.")
    sources = sorted(input_dir.glob("*.png"))
    if not sources:
        raise FileNotFoundError(f"No PNG labels found in {input_dir}")
    outputs = [output_dir / source.name for source in sources]
    for output in outputs:
        if output.exists():
            raise FileExistsError(f"Output already exists; choose a new directory: {output}")

    output_dir.mkdir(parents=True, exist_ok=True)
    for source, output in zip(sources, outputs):
        with Image.open(source) as image:
            mask = np.array(image)
        labels = add_close_nucleus_boundaries(mask, max_gap_pixels)
        # Display-friendly storage values; training maps these back to IDs 0/1/2.
        stored_values = np.array([0, 128, 255], dtype=np.uint8)[labels]
        Image.fromarray(stored_values).save(output)
        counts = np.bincount(labels.ravel(), minlength=3)
        print(f"{output.name}: background={counts[0]}, nucleus={counts[1]}, boundary={counts[2]}")
    return outputs


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[2] / "data" / "nucleus_data"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=data_dir / "labels")
    parser.add_argument("--output-dir", type=Path, default=data_dir / "labels_with_boundaries")
    parser.add_argument("--max-gap-pixels", type=int, default=2)
    args = parser.parse_args()
    outputs = generate_boundary_labels(args.input_dir, args.output_dir, args.max_gap_pixels)
    print(f"Created {len(outputs)} three-class masks in {args.output_dir}. Originals unchanged.")
