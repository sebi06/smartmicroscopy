"""Compatibility facade for translocation assay helpers.

New code can import focused modules directly:

* translocation_assay_core for shared types and constants
* translocation_assay_segmentation for segmentation and object measurement
* translocation_assay_analysis for fitting and scene aggregation
* translocation_assay_plotting for plots and output files
* translocation_assay_widgets for notebook widgets
"""

from translocation_assay_core import (
    AssayResults,
    LOGGER,
    PlotBackend,
    THRESHOLD_METHODS,
    ThresholdMethod,
)
from translocation_assay_segmentation import (
    contact_pixels,
    make_ring_labels,
    measure_scene_objects,
    segment_nuclei,
)
from translocation_assay_analysis import (
    analyze_scenes,
    dose_response_table,
    finite_mean,
    fit_hill,
    hill_4pl,
    summarize_wells,
)
from translocation_assay_plotting import (
    save_dose_response_plot,
    save_heatmaps,
    save_segmentation_example,
    write_analysis_outputs,
)
from translocation_assay_widgets import (
    display_scrollable_table,
    make_channel_preview,
    make_field_tuner,
)

__all__ = [
    "AssayResults",
    "LOGGER",
    "PlotBackend",
    "THRESHOLD_METHODS",
    "ThresholdMethod",
    "analyze_scenes",
    "contact_pixels",
    "display_scrollable_table",
    "dose_response_table",
    "finite_mean",
    "fit_hill",
    "hill_4pl",
    "make_channel_preview",
    "make_field_tuner",
    "make_ring_labels",
    "measure_scene_objects",
    "save_dose_response_plot",
    "save_heatmaps",
    "save_segmentation_example",
    "segment_nuclei",
    "summarize_wells",
    "write_analysis_outputs",
]
