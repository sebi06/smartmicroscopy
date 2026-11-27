"""Interactive widgets and displays for translocation assays."""

from __future__ import annotations

from collections.abc import Callable
from functools import lru_cache
from typing import Any, cast, get_type_hints

import numpy as np
import pandas as pd

from translocation_assay_core import THRESHOLD_METHODS, ThresholdMethod
from translocation_assay_segmentation import (
    make_ring_labels,
    measure_scene_objects,
    segment_nuclei,
)



def display_scrollable_table(
    table: pd.DataFrame,
    max_height_px: int = 320,
    *,
    max_rows: int | None = None,
    show_index: bool = False,
    show_row_count: bool = False,
) -> None:
    """Display a DataFrame with configurable preview and scrolling options.

    Args:
        table: DataFrame to display without modifying it.
        max_height_px: Positive maximum table height in pixels.
        max_rows: Positive preview row limit; None displays all rows.
        show_index: Include the DataFrame index.
        show_row_count: Report displayed and total row counts.
    """
    from IPython.display import HTML, display

    if (
        isinstance(max_height_px, bool)
        or not isinstance(max_height_px, int)
        or max_height_px < 1
    ):
        raise ValueError("max_height_px must be a positive integer.")
    if max_rows is not None and (
        isinstance(max_rows, bool) or not isinstance(max_rows, int) or max_rows < 1
    ):
        raise ValueError("max_rows must be a positive integer or None.")

    preview_table = table if max_rows is None else table.head(max_rows)
    if show_row_count:
        if len(preview_table) == len(table):
            print(f"Showing all {len(table):,} rows.")
        else:
            print(f"Showing first {len(preview_table):,} of {len(table):,} rows.")
    display(
        HTML(
            f'<div style="max-height: {max_height_px}px; max-width: 100%; overflow: auto;">'
            + preview_table.to_html(index=show_index, max_rows=None, max_cols=None)
            + "</div>"
        )
    )


def make_channel_preview(egfp: np.ndarray, dapi: np.ndarray) -> Any:
    """Build an interactive Stackview preview for EGFP and DAPI.

    Args:
        egfp: Two-dimensional EGFP intensity image.
        dapi: Two-dimensional DAPI intensity image with the same shape.

    Returns:
        A Stackview interactive widget for toggling the two channels.

    Raises:
        ValueError: If the channels are not matching, nonempty 2D arrays.

    Notes:
        Widget dependencies are imported only when this function is called.
    """
    import stackview
    from ipywidgets import ToggleButton
    from matplotlib.colors import Normalize

    if egfp.ndim != 2 or dapi.shape != egfp.shape or not egfp.size:
        raise ValueError("The preview requires matching, nonempty 2D channels.")

    rgb_channels = [
        np.asarray(stackview.create_colormap(color)(Normalize()(image), bytes=True))[
            ..., :3
        ].astype(np.uint16)
        for image, color in ((egfp, "pure_green"), (dapi, "pure_blue"))
    ]

    def overlay(
        background: np.ndarray,
        is_egfp: bool = True,
        is_dapi: bool = True,
    ) -> np.ndarray:
        """Compose selected channels without modifying the input images."""
        composite = background.astype(np.uint16)
        if is_egfp:
            composite += rgb_channels[0]
        if is_dapi:
            composite += rgb_channels[1]
        return np.minimum(composite, 255).astype(np.uint8)

    return stackview.interact(
        overlay,
        np.zeros((*egfp.shape, 3), dtype=np.uint8),
        is_egfp=ToggleButton(value=True, description="EGFP"),
        is_dapi=ToggleButton(value=True, description="DAPI"),
    )


def make_field_tuner(
    initial_well: str,
    *,
    field_reader: Callable[[int], Any],
    scene_wells: dict[int, str],
    channel_indices: dict[str, int],
    pixel_spacing_um: tuple[float, float],
    min_nucleus_area_px: int = 40,
    min_nucleus_distance_px: int = 8,
    ring_width_um: float | None = 2.0,
    ring_width_px: float | None = None,
    ratio_threshold: float = 2.0,
    threshold_method: ThresholdMethod = "otsu",
) -> Any:
    """Build a Stackview field tuner without changing analysis settings.

    Args:
        initial_well: Acquired well to display initially.
        field_reader: Callback loading a stored scene as a channel-indexed
            xarray DataArray.
        scene_wells: Mapping from stored scene indices to well names.
        channel_indices: EGFP and DAPI channel positions in each field.
        pixel_spacing_um: Physical pixel sizes in (Y, X) order.
        min_nucleus_area_px: Initial minimum retained nucleus area in pixels.
        min_nucleus_distance_px: Initial watershed peak separation in pixels.
        ring_width_um: Initial physical ring width, or None for pixel mode.
        ring_width_px: Initial pixel ring width, or None for physical mode.
        ratio_threshold: Initial finite nucleus/ring response cutoff.
        threshold_method: Initial global DAPI threshold method.

    Returns:
        An ipywidgets VBox with well/field controls, overlays, and live counts.

    Raises:
        ValueError: If the initial well is absent or ring units are ambiguous.

    Notes:
        Widget dependencies are imported only when this function is called.
        Only the current field is cached. Slider changes do not modify input
        arrays, analysis settings, or exported results.
    """
    import ipywidgets as widgets
    import stackview
    from matplotlib.colors import Normalize
    from skimage.segmentation import find_boundaries

    scene_wells = dict(scene_wells)
    well_scenes = {
        well: sorted(scene for scene, name in scene_wells.items() if name == well)
        for well in sorted(set(scene_wells.values()))
    }
    if initial_well not in well_scenes:
        raise ValueError(f"No acquired fields for well {initial_well}.")
    if (ring_width_um is None) == (ring_width_px is None):
        raise ValueError("Specify exactly one ring width in micrometers or pixels.")
    if threshold_method not in THRESHOLD_METHODS:
        raise ValueError(f"Unsupported threshold method: {threshold_method}")
    channels = dict(channel_indices)
    spacing = pixel_spacing_um
    use_microns = ring_width_um is not None
    configured_width = ring_width_um if ring_width_um is not None else ring_width_px
    assert configured_width is not None

    well_control = widgets.Dropdown(
        options=list(well_scenes),
        value=initial_well,
        description="Well",
    )
    field_control = widgets.SelectionSlider(
        options=[
            (f"Field {number + 1} (scene {scene})", scene)
            for number, scene in enumerate(well_scenes[initial_well])
        ],
        description="Field",
        continuous_update=False,
        layout=widgets.Layout(width="500px", max_width="100%"),
    )
    status = widgets.HTML()

    @lru_cache(maxsize=1)
    def load_field(scene_index: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Keep only the current field in memory while parameters change."""
        field = field_reader(scene_index)
        egfp, dapi = (
            np.asarray(field.isel(C=channels[name]).squeeze(drop=True).values)
            for name in ("EGFP", "DAPI")
        )
        if egfp.ndim != 2 or dapi.shape != egfp.shape or not egfp.size:
            raise ValueError("The tuner requires matching, nonempty 2D channels.")
        composite = np.stack(
            (np.zeros(egfp.shape), Normalize()(egfp), Normalize()(dapi)),
            axis=-1,
        ).astype(np.float32)
        return egfp, dapi, composite

    def render_field(
        background: np.ndarray,
        scene_index: int = 0,
        min_area_px: int = 40,
        min_distance_px: int = 8,
        ring_width: float = 2.0,
        ratio_cutoff: float = 2.0,
        threshold_method: str = "otsu",
        show_nuclei: bool = True,
        show_rings: bool = True,
        show_responders: bool = True,
    ) -> np.ndarray:
        """Overlay nuclei, rings, and above-threshold nuclei on EGFP/DAPI."""
        egfp, dapi, composite = load_field(scene_index)
        nuclei, threshold = segment_nuclei(
            dapi,
            min_area_px=min_area_px,
            min_distance_px=min_distance_px,
            threshold_method=cast(ThresholdMethod, threshold_method),
        )
        rings = make_ring_labels(
            nuclei,
            ring_width_um=ring_width if use_microns else None,
            pixel_spacing_um=spacing,
            ring_width_px=None if use_microns else ring_width,
        )
        measurements = measure_scene_objects(
            egfp,
            nuclei,
            rings,
            spacing,
            scene_wells[scene_index],
            scene_index,
            threshold,
        )
        ratios = np.array([record["TranslocationRatio"] for record in measurements])
        valid = np.isfinite(ratios)
        responding = valid & (ratios >= ratio_cutoff)
        fraction = f"{responding.sum() / valid.sum():.1%}" if valid.any() else "n/a"
        status.value = (
            f"<b>Well {scene_wells[scene_index]}, scene {scene_index}</b>: "
            f"{len(measurements)} nuclei; {valid.sum()} valid ratios; "
            f"{fraction} at or above {ratio_cutoff:g}; "
            f"DAPI {threshold_method.title()} {threshold:.2f}."
        )
        overlay = composite.copy()
        if show_rings:
            overlay[find_boundaries(rings, mode="inner") & (rings > 0)] = (1, 0, 1)
        if show_nuclei:
            overlay[find_boundaries(nuclei, mode="inner") & (nuclei > 0)] = (1, 1, 1)
        if show_responders:
            responding_labels = np.flatnonzero(responding) + 1
            responders = np.isin(nuclei, responding_labels) & (nuclei > 0)
            overlay[responders] = (1, 1, 0)
        return (np.clip(overlay, 0, 1) * 255).astype(background.dtype)

    def select_well(change: dict[str, Any]) -> None:
        """Update the field slider to the selected well's stored scenes."""
        field_control.options = [
            (f"Field {number + 1} (scene {scene})", scene)
            for number, scene in enumerate(well_scenes[change["new"]])
        ]

    initial_shape = load_field(well_scenes[initial_well][0])[1].shape
    render_field.__annotations__ = get_type_hints(render_field)
    well_control.observe(select_well, names="value")
    view = stackview.interact(
        render_field,
        np.zeros((*initial_shape, 3), dtype=np.uint8),
        continuous_update=False,
        scene_index=field_control,
        threshold_method=widgets.Dropdown(
            options=[(name.title(), name) for name in THRESHOLD_METHODS],
            value=threshold_method,
            description="Threshold",
        ),
        min_area_px=widgets.IntSlider(
            value=min_nucleus_area_px,
            min=1,
            max=max(400, min_nucleus_area_px * 2),
            description="Min area (px)",
            continuous_update=False,
        ),
        min_distance_px=widgets.IntSlider(
            value=min_nucleus_distance_px,
            min=1,
            max=max(40, min_nucleus_distance_px * 2),
            description="Peak spacing (px)",
            style={"description_width": "initial"},
            tooltip="Minimum spacing between watershed seed peaks, not a gap between nuclei or rings.",
            continuous_update=False,
        ),
        ring_width=widgets.FloatSlider(
            value=configured_width,
            min=min(0.1, configured_width),
            max=max(10.0 if use_microns else 50.0, configured_width * 2),
            step=0.1 if use_microns else 1.0,
            description="Ring (um)" if use_microns else "Ring (px)",
            continuous_update=False,
        ),
        ratio_cutoff=widgets.FloatSlider(
            value=ratio_threshold,
            min=min(0.1, ratio_threshold),
            max=max(10.0, ratio_threshold * 2),
            step=0.1,
            description="Ratio cutoff",
            continuous_update=False,
        ),
    )
    return widgets.VBox([well_control, status, view])
