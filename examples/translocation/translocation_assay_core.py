"""Shared types and constants for translocation assay helpers."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from skimage.filters import (
    threshold_isodata,
    threshold_li,
    threshold_mean,
    threshold_otsu,
    threshold_triangle,
    threshold_yen,
)

LOGGER = logging.getLogger("translocation_assay")
PlotBackend = Literal["plotly", "seaborn"]
ThresholdMethod = Literal["otsu", "li", "yen", "triangle", "isodata", "mean"]
THRESHOLD_METHODS = {
    "otsu": threshold_otsu,
    "li": threshold_li,
    "yen": threshold_yen,
    "triangle": threshold_triangle,
    "isodata": threshold_isodata,
    "mean": threshold_mean,
}

@dataclass
class AssayResults:
    """Tables and plot inputs produced from the scanned CZI scenes.

    Attributes:
        cell_table: Object-level nucleus and ring measurements.
        well_table: Aggregated measurements and plate-layout values per well.
        dose_table: Dose-response measurements grouped by drug and dose.
        fits: Hill-fit parameters and status messages keyed by drug name.
        ec50_table: EC50 and fitted-parameter values per drug and dose unit.
        segmentation_example: Optional DAPI, nucleus, ring, well, scene, threshold,
            and RGB composite arrays for the preview plot.
        fields_processed: Number of well fields that contributed to the analysis.
    """

    cell_table: pd.DataFrame
    well_table: pd.DataFrame
    dose_table: pd.DataFrame
    fits: dict[str, tuple[dict[str, float] | None, str]]
    ec50_table: pd.DataFrame
    segmentation_example: (
        tuple[np.ndarray, np.ndarray, np.ndarray, str, int, float, np.ndarray] | None
    )
    fields_processed: int
