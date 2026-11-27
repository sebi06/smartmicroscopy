"""Nucleus segmentation and ring measurement helpers."""

from __future__ import annotations

from typing import Any, cast

import numpy as np
from numpy.typing import NDArray
from scipy import ndimage as ndi
from skimage.feature import peak_local_max
from skimage.morphology import remove_small_objects
from skimage.segmentation import relabel_sequential, watershed

from translocation_assay_core import THRESHOLD_METHODS, ThresholdMethod



def segment_nuclei(
    dapi: np.ndarray,
    min_area_px: int,
    min_distance_px: int,
    *,
    threshold_method: ThresholdMethod = "otsu",
) -> tuple[np.ndarray, float]:
    """Threshold DAPI and split touching nuclei with distance watershed.

    Args:
        dapi: DAPI intensity plane; non-finite pixels are excluded.
        min_area_px: Minimum retained nucleus area in pixels.
        min_distance_px: Minimum watershed peak separation in pixels.
        threshold_method: Global scikit-image threshold method: otsu, li,
            yen, triangle, isodata, or mean. Otsu preserves the default.

    Returns:
        Sequential int32 nucleus labels and the scalar DAPI threshold.
        Constant images have no foreground; images without finite pixels
        return empty labels and a NaN threshold.

    Raises:
        ValueError: If the threshold method is unsupported.
    """
    threshold_function = THRESHOLD_METHODS.get(threshold_method)
    if threshold_function is None:
        raise ValueError(
            f"Unsupported threshold method {threshold_method!r}; choose from {', '.join(THRESHOLD_METHODS)}."
        )
    image = np.asarray(dapi)
    finite = np.isfinite(image)
    if not finite.any():
        return np.zeros(image.shape, dtype=np.int32), float("nan")

    values = image[finite]
    threshold = (
        float(values[0])
        if np.all(values == values[0])
        else float(threshold_function(values))
    )
    foreground = finite & (image > threshold)
    foreground = remove_small_objects(foreground, max_size=min_area_px - 1)
    foreground = cast(NDArray[np.bool_], ndi.binary_fill_holes(foreground))
    if not foreground.any():
        return np.zeros(image.shape, dtype=np.int32), threshold

    distance = cast(NDArray[np.float64], ndi.distance_transform_edt(foreground))
    peaks = cast(
        NDArray[np.intp],
        peak_local_max(
            distance,
            min_distance=min_distance_px,
            labels=foreground,
            exclude_border=False,
        ),
    )
    markers = np.zeros(image.shape, dtype=np.int32)
    if peaks.size:
        markers[tuple(peaks.T)] = np.arange(1, len(peaks) + 1)
    else:
        markers, _ = cast(tuple[NDArray[np.int32], int], ndi.label(foreground))

    labels = watershed(-distance, markers, mask=foreground)
    labels = remove_small_objects(labels, max_size=min_area_px - 1)
    labels, _, _ = relabel_sequential(labels)
    return labels.astype(np.int32, copy=False), threshold


def contact_pixels(labels: np.ndarray, neighboring_labels: np.ndarray) -> np.ndarray:
    """Mark pixels adjacent to a differently labeled object in 8-connectivity.

    Args:
        labels: Integer label image whose object boundaries are inspected.
        neighboring_labels: Integer label image against which adjacent pixels
            are compared.

    Returns:
        A boolean mask identifying boundary pixels belonging to two different
        positive labels.
    """
    height, width = labels.shape
    contacts = np.zeros(labels.shape, dtype=bool)
    for row_offset in (-1, 0, 1):
        for column_offset in (-1, 0, 1):
            if row_offset == 0 and column_offset == 0:
                continue
            source_rows = slice(max(0, -row_offset), min(height, height - row_offset))
            target_rows = slice(max(0, row_offset), min(height, height + row_offset))
            source_columns = slice(
                max(0, -column_offset), min(width, width - column_offset)
            )
            target_columns = slice(
                max(0, column_offset), min(width, width + column_offset)
            )
            source = labels[source_rows, source_columns]
            target = neighboring_labels[target_rows, target_columns]
            contacts[source_rows, source_columns] |= (
                (source > 0) & (target > 0) & (source != target)
            )
    return contacts


def make_ring_labels(
    nuclei: np.ndarray,
    ring_width_um: float | None,
    pixel_spacing_um: tuple[float, float],
    ring_width_px: float | None = None,
) -> np.ndarray:
    """Expand labeled nuclei into separate outer rings for EGFP measurement.

    Args:
        nuclei: 2D label image: zero is background, positive integers identify
            individual nuclei.
        ring_width_um: Maximum outward distance in micrometers, or None when
            specifying the width in pixels instead.
        pixel_spacing_um: Physical pixel sizes in (Y, X) order. Used only for
            micrometer distances, including images with unequal X/Y spacing.
        ring_width_px: Maximum outward distance in pixels, or None when
            specifying the width in micrometers instead.

    Returns:
        An int32 image with the same shape as nuclei. Each retained ring pixel
        carries its nucleus's label; nuclei and unassigned pixels are zero.
        Rings may be truncated by other objects or the image boundary.
    """
    # Reject both widths being set or both being None: these are alternative
    # units for one distance, not two independent ring settings.
    if (ring_width_um is None) == (ring_width_px is None):
        raise ValueError("Specify exactly one ring width in microns or pixels.")
    if not np.any(nuclei):
        return np.zeros(nuclei.shape, dtype=np.int32)

    # Physical spacing scales Y/X distances to micrometers. Unit spacing
    # instead measures ordinary Euclidean distance in pixel coordinates.
    if ring_width_um is not None:
        sampling = pixel_spacing_um
        max_distance = ring_width_um
    else:
        assert ring_width_px is not None
        sampling = (1.0, 1.0)
        max_distance = ring_width_px
    # Move the inclusive cutoff one floating-point step upward to tolerate
    # tiny rounding differences for pixels exactly at the requested width.
    max_distance = np.nextafter(float(max_distance), np.inf)

    # SciPy measures each nonzero pixel's distance to the nearest zero pixel.
    # Here background is True (1), and nuclei are False (0), so this finds
    # distance to a nucleus and the (Y, X) coordinates of its nearest pixel.
    distances, nearest_indices = cast(
        tuple[NDArray[np.float64], NDArray[np.int32]],
        ndi.distance_transform_edt(
            nuclei == 0,
            sampling=sampling,
            return_indices=True,
        ),
    )
    # Look up the nucleus ID at those coordinates. Each background pixel gets
    # one candidate owner, even where rings from nearby nuclei would overlap.
    nearest_nuclei = nuclei[tuple(nearest_indices)]

    # Keep only background pixels within the chosen distance of their owner.
    # Nucleus interiors and pixels outside the ring width remain zero.
    ring_labels = np.where(
        (nuclei == 0) & (distances <= max_distance) & (nearest_nuclei > 0),
        nearest_nuclei,
        0,
    ).astype(np.int32, copy=False)

    # Remove ring pixels touching a DIFFERENT nucleus, then pixels touching
    # another ring label. Both checks include diagonal neighbors; contact
    # with the ring's own nucleus is allowed because their labels match.
    ring_labels[contact_pixels(ring_labels, nuclei)] = 0
    ring_labels[contact_pixels(ring_labels, ring_labels)] = 0

    return ring_labels


def measure_scene_objects(
    egfp: np.ndarray,
    nuclei: np.ndarray,
    rings: np.ndarray,
    pixel_spacing_um: tuple[float, float],
    well_name: str,
    scene_index: int,
    dapi_threshold: float,
) -> list[dict[str, Any]]:
    """Measure EGFP intensity and area for each nucleus and assigned ring.

    Args:
        egfp: Two-dimensional EGFP intensity image.
        nuclei: Sequential nucleus label image.
        rings: Nucleus-associated ring label image.
        pixel_spacing_um: Physical pixel size in (Y, X) order.
        well_name: Canonical name of the measured well.
        scene_index: Zero-based stored scene index.
        dapi_threshold: Scalar DAPI threshold used to segment the scene.

    Returns:
        One measurement record per nucleus, or an empty list if no nuclei exist.

    Raises:
        ValueError: If the EGFP, nucleus, and ring arrays do not have matching shapes.
    """
    if egfp.shape != nuclei.shape or nuclei.shape != rings.shape:
        raise ValueError("EGFP, nucleus, and ring arrays must have matching shapes.")

    object_count = int(nuclei.max())
    if not object_count:
        return []

    # Compute areas and sums for nuclei and rings.
    nucleus_areas = np.bincount(nuclei.ravel(), minlength=object_count + 1)
    nucleus_sums = np.bincount(
        nuclei.ravel(), weights=egfp.ravel(), minlength=object_count + 1
    )
    ring_areas = np.bincount(rings.ravel(), minlength=object_count + 1)
    ring_sums = np.bincount(
        rings.ravel(), weights=egfp.ravel(), minlength=object_count + 1
    )
    pixel_area_um2 = pixel_spacing_um[0] * pixel_spacing_um[1]
    rows: list[dict[str, Any]] = []

    for object_id in range(1, object_count + 1):
        nucleus_area = int(nucleus_areas[object_id])
        ring_area = int(ring_areas[object_id])
        mean_nucleus = float(nucleus_sums[object_id] / nucleus_area)
        mean_ring = (
            float(ring_sums[object_id] / ring_area) if ring_area else float("nan")
        )
        ratio = (
            mean_nucleus / mean_ring
            if np.isfinite(mean_ring) and mean_ring > 0
            else float("nan")
        )
        rows.append(
            {
                "Well": well_name,
                "SceneIndex": scene_index,
                "ObjectID": f"{well_name}_S{scene_index:03d}_N{object_id:04d}",
                "NucleusAreaPx": nucleus_area,
                "NucleusAreaUm2": nucleus_area * pixel_area_um2,
                "RingAreaPx": ring_area,
                "MeanIntNuc": mean_nucleus,
                "MeanIntRing": mean_ring,
                "TranslocationRatio": ratio,
                "DapiThreshold": dapi_threshold,
            }
        )

    return rows


def _segmentation_edges(
    nuclei: np.ndarray,
    rings: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Create boundary masks for nucleus and ring label images."""
    structure = np.ones((3, 3), dtype=bool)
    nucleus_mask = nuclei > 0
    ring_mask = rings > 0
    dilated_nucleus_background = cast(
        NDArray[np.bool_], ndi.binary_dilation(~nucleus_mask, structure=structure)
    )
    dilated_ring_background = cast(
        NDArray[np.bool_], ndi.binary_dilation(~ring_mask, structure=structure)
    )
    nucleus_edges = (nucleus_mask & dilated_nucleus_background) | contact_pixels(
        nuclei, nuclei
    )
    ring_edges = (ring_mask & dilated_ring_background) | contact_pixels(rings, rings)
    return nucleus_edges, ring_edges


def _channel_composite(images: list[np.ndarray], colors: list[str]) -> np.ndarray:
    """Color channels with microfilm using CZI ARGB colors and black minima."""
    from matplotlib.colors import LinearSegmentedColormap
    from microfilm.colorify import multichannel_to_rgb

    if len(images) != len(colors):
        raise ValueError("Each channel must have one CZI display color.")
    colormaps = []
    limits = []
    cleaned = []
    for index, (image, color) in enumerate(zip(images, colors, strict=True)):
        rgb = color.removeprefix("#")
        if len(rgb) == 8:
            rgb = rgb[2:]
        if len(rgb) != 6:
            raise ValueError(f"Invalid CZI channel color: {color!r}")
        colormaps.append(
            LinearSegmentedColormap.from_list(f"channel_{index}", ["black", f"#{rgb}"])
        )
        finite = image[np.isfinite(image)]
        low, high = np.percentile(finite, (1, 99.5)) if finite.size else (0.0, 1.0)
        if high <= low:
            low, high = 0.0, max(float(high), 1.0)
        limits.append([float(low), float(high)])
        cleaned.append(np.where(np.isfinite(image), image, low))
    composite, _, _, _ = multichannel_to_rgb(
        cleaned,
        cmaps=colormaps,
        rescale_type="limits",
        limits=limits,
        proj_type="sum",
    )
    return np.rint(np.clip(composite[:, :, :3], 0.0, 1.0) * 255).astype(np.uint8)
