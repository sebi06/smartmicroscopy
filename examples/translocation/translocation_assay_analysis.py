"""Well aggregation, dose-response fitting, and scene analysis."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
from czitools.metadata_tools import CziMetadata

from translocation_assay_core import (
    AssayResults,
    LOGGER,
    THRESHOLD_METHODS,
    ThresholdMethod,
)
from translocation_assay_io import OmeZarrPlate
from translocation_assay_segmentation import (
    _channel_composite,
    make_ring_labels,
    measure_scene_objects,
    segment_nuclei,
)



def finite_mean(values: list[float]) -> float:
    """Return the mean of finite values, or NaN when none are available.

    Args:
        values: Values to filter and average.

    Returns:
        The arithmetic mean of finite values, or NaN if no finite values exist.
    """
    array = np.asarray(values, dtype=float)
    array = array[np.isfinite(array)]

    return float(np.mean(array)) if array.size else float("nan")


def summarize_wells(
    metadata: CziMetadata | OmeZarrPlate,
    cells_by_well: dict[str, list[dict[str, Any]]],
    scene_indices_by_well: dict[str, list[int]],
    thresholds_by_well: dict[str, list[float]],
    ratio_threshold: float,
    ring_width_um: float | None,
    ring_width_px: float | None,
    plate_layout: dict[str, dict[str, Any]],
) -> pd.DataFrame:
    """Create one well-level record for every declared HCS well.

    Args:
        metadata: CZI or OME-Zarr metadata containing the HCS plate.
        cells_by_well: Object-level measurements grouped by canonical well name.
        scene_indices_by_well: Stored scene indices grouped by well name.
        thresholds_by_well: DAPI thresholds measured for each well.
        ratio_threshold: Nucleus/ring ratio used to count positive objects.
        ring_width_um: Ring width in micrometers, or None for pixel units.
        ring_width_px: Ring width in pixels, or None for micrometer units.
        plate_layout: Well assignments for drug, dose, unit, and control values.

    Returns:
        One row per HCS well with object, intensity, ratio, threshold, and
        plate-layout fields.

    Raises:
        ValueError: If the metadata do not contain an HCS plate.
    """
    if metadata.hcs is None:
        raise ValueError("No HCS plate is available for well summarization.")
    rows: list[dict[str, Any]] = []
    for well in metadata.hcs.wells:
        name = well.canonical_name
        cells = cells_by_well.get(name, [])
        ratios = [float(cell["TranslocationRatio"]) for cell in cells]
        valid_ratios = [value for value in ratios if np.isfinite(value)]
        dose = plate_layout.get(
            name,
            {
                "Drug": "Unassigned",
                "Dose": np.nan,
                "DoseUnit": "",
                "Control": "Blank or unassigned",
            },
        )
        row_name = name.rstrip("0123456789")
        rows.append(
            {
                "Well": name,
                "WellPath": well.canonical_path,
                "Row": row_name,
                "Column": int(name[len(row_name) :]),
                "SceneIndices": ",".join(
                    str(value) for value in sorted(scene_indices_by_well.get(name, []))
                ),
                "FieldCount": len(scene_indices_by_well.get(name, [])),
                "NumberOfObjects": len(cells),
                "MeanIntNuc": finite_mean(
                    [float(cell["MeanIntNuc"]) for cell in cells]
                ),
                "MeanIntRing": finite_mean(
                    [float(cell["MeanIntRing"]) for cell in cells]
                ),
                "MeanTranslocationRatio": finite_mean(valid_ratios),
                "MedianTranslocationRatio": (
                    float(np.median(valid_ratios)) if valid_ratios else float("nan")
                ),
                "FractionAboveThreshold": (
                    float(np.mean(np.asarray(valid_ratios) >= ratio_threshold))
                    if valid_ratios
                    else float("nan")
                ),
                "DapiThreshold": finite_mean(thresholds_by_well.get(name, [])),
                "RingWidthUm": ring_width_um,
                "RingWidthPx": ring_width_px,
                **dose,
            }
        )

    return pd.DataFrame(rows)


def dose_response_table(
    cell_table: pd.DataFrame,
    well_table: pd.DataFrame,
    ratio_threshold: float,
) -> pd.DataFrame:
    """Aggregate treated wells and cells at each supplied drug dose.

    Args:
        cell_table: Object-level measurements from all processed scenes.
        well_table: Well-level summary measurements and plate assignments.
        ratio_threshold: Nucleus/ring ratio above which a cell is positive.

    Returns:
        One row per drug, dose unit, and dose for the non-control treatments.
    """

    rows: list[dict[str, Any]] = []
    treatments = well_table[
        well_table["Control"].eq("") & np.isfinite(well_table["Dose"])
    ]

    for (drug, unit), drug_wells in treatments.groupby(
        ["Drug", "DoseUnit"], sort=False
    ):
        for dose, dose_wells in drug_wells.groupby("Dose", sort=True):
            wells = dose_wells["Well"].tolist()
            cells = cell_table[cell_table["Well"].isin(wells)]
            ratios = pd.to_numeric(cells["TranslocationRatio"], errors="coerce")
            ratios = ratios[np.isfinite(ratios)]
            matching_wells = well_table[well_table["Well"].isin(wells)]
            replicate_fractions = pd.to_numeric(
                matching_wells["FractionAboveThreshold"], errors="coerce"
            ).dropna()
            rows.append(
                {
                    "Drug": drug,
                    "Dose": dose,
                    "DoseUnit": unit,
                    "NumberOfWells": len(wells),
                    "WellsWithObjects": int(
                        (matching_wells["NumberOfObjects"] > 0).sum()
                    ),
                    "NumberOfCellsWithValidRatio": int(ratios.size),
                    "FractionAboveThreshold": (
                        float((ratios >= ratio_threshold).mean())
                        if ratios.size
                        else float("nan")
                    ),
                    "MeanWellFractionAboveThreshold": (
                        float(replicate_fractions.mean())
                        if not replicate_fractions.empty
                        else float("nan")
                    ),
                    "MedianTranslocationRatio": (
                        float(ratios.median()) if ratios.size else float("nan")
                    ),
                }
            )
    return pd.DataFrame(rows)


def hill_4pl(
    dose: np.ndarray,
    bottom: float,
    top: float,
    ec50: float,
    hill_slope: float,
) -> np.ndarray:
    """Evaluate a four-parameter increasing Hill curve.

    Args:
        dose: Dose values at which to evaluate the curve.
        bottom: Lower response asymptote.
        top: Upper response asymptote.
        ec50: Dose producing a response halfway between the asymptotes.
        hill_slope: Hill slope coefficient.

    Returns:
        Predicted response values with the same shape as ``dose``.
    """

    return bottom + (top - bottom) / (1.0 + (ec50 / dose) ** hill_slope)


def fit_hill(
    doses: np.ndarray,
    responses: np.ndarray,
) -> tuple[dict[str, float] | None, str]:
    """
    Fit a bounded four-parameter Hill curve with a NumPy grid search.

    Args:
        doses (np.ndarray): Positive, finite dose values.
        responses (np.ndarray): Finite response values corresponding to each dose.

    Returns:
        tuple[dict[str, float] | None, str]: The fitted parameters and RMSE if
            successful, otherwise None and a status message describing why fitting
            failed.
    """

    valid = np.isfinite(doses) & np.isfinite(responses) & (doses > 0)
    doses = np.asarray(doses[valid], dtype=float)
    responses = np.asarray(responses[valid], dtype=float)

    if doses.size < 4:
        return None, "At least four finite dose responses are required."

    if np.ptp(responses) < 1e-6:
        return None, "Responses are constant; EC50 is not identifiable."

    lower_dose = float(np.min(doses))
    upper_dose = float(np.max(doses))
    responses = np.clip(responses, 0.0, 1.0)

    def search(
        ec50_values: np.ndarray,
        slope_values: np.ndarray,
    ) -> tuple[dict[str, float], float]:
        log_doses = np.log(doses)
        log_ec50 = np.log(ec50_values)[:, None, None]
        slope_grid = slope_values[None, :, None]
        log_ratio = (log_ec50 - log_doses[None, None, :]) * slope_grid
        sigmoid = 1.0 / (1.0 + np.exp(np.clip(log_ratio, -700.0, 700.0)))
        grid_shape = sigmoid.shape[:2]
        mean_response = float(np.mean(responses))
        centered_response = responses - mean_response
        mean_sigmoid = np.mean(sigmoid, axis=2)
        centered_sigmoid = sigmoid - mean_sigmoid[:, :, None]
        variance = np.sum(centered_sigmoid**2, axis=2)
        amplitude = np.divide(
            np.sum(centered_sigmoid * centered_response[None, None, :], axis=2),
            variance,
            out=np.zeros(grid_shape, dtype=float),
            where=variance > 0,
        )
        bottom = mean_response - amplitude * mean_sigmoid
        top = bottom + amplitude
        best_error = np.full(grid_shape, np.inf, dtype=float)
        best_bottom = np.zeros(grid_shape, dtype=float)
        best_top = np.zeros(grid_shape, dtype=float)

        def consider(
            candidate_bottom: np.ndarray,
            candidate_top: np.ndarray,
            allowed: np.ndarray,
        ) -> None:
            prediction = (
                candidate_bottom[:, :, None]
                + (candidate_top - candidate_bottom)[:, :, None] * sigmoid
            )
            errors = np.sum((prediction - responses[None, None, :]) ** 2, axis=2)
            errors = np.where(allowed, errors, np.inf)
            improved = errors < best_error
            best_error[improved] = errors[improved]
            best_bottom[improved] = candidate_bottom[improved]
            best_top[improved] = candidate_top[improved]

        interior = (
            np.isfinite(bottom)
            & np.isfinite(top)
            & (amplitude >= 0.0)
            & (bottom >= 0.0)
            & (top <= 1.0)
        )
        consider(bottom, top, interior)

        sigmoid_squared = np.sum(sigmoid**2, axis=2)
        lower_amplitude = np.divide(
            np.sum(sigmoid * responses[None, None, :], axis=2),
            sigmoid_squared,
            out=np.zeros(grid_shape, dtype=float),
            where=sigmoid_squared > 0,
        )
        lower_amplitude = np.clip(lower_amplitude, 0.0, 1.0)
        consider(
            np.zeros(grid_shape),
            lower_amplitude,
            np.ones(grid_shape, dtype=bool),
        )

        inverse = 1.0 - sigmoid
        inverse_squared = np.sum(inverse**2, axis=2)
        upper_amplitude = np.divide(
            np.sum(inverse * (1.0 - responses)[None, None, :], axis=2),
            inverse_squared,
            out=np.zeros(grid_shape, dtype=float),
            where=inverse_squared > 0,
        )
        upper_amplitude = np.clip(upper_amplitude, 0.0, 1.0)
        consider(
            1.0 - upper_amplitude,
            np.ones(grid_shape),
            np.ones(grid_shape, dtype=bool),
        )

        constant = np.full(grid_shape, mean_response, dtype=float)
        consider(constant, constant, np.ones(grid_shape, dtype=bool))
        best_index = np.unravel_index(np.argmin(best_error), best_error.shape)
        ec50_index, slope_index = best_index
        parameters = {
            "Bottom": float(best_bottom[best_index]),
            "Top": float(best_top[best_index]),
            "EC50": float(ec50_values[ec50_index]),
            "HillSlope": float(slope_values[slope_index]),
        }
        return parameters, float(best_error[best_index])

    min_ec50 = lower_dose / 100.0
    max_ec50 = upper_dose * 100.0
    fit, error = search(
        np.geomspace(min_ec50, max_ec50, 301),
        np.linspace(0.05, 5.0, 121),
    )
    for log_span, slope_span in ((0.15, 0.5), (0.03, 0.1)):
        ec50_values = np.geomspace(
            max(min_ec50, fit["EC50"] / (10.0**log_span)),
            min(max_ec50, fit["EC50"] * (10.0**log_span)),
            101,
        )
        slope_values = np.linspace(
            max(0.05, fit["HillSlope"] - slope_span),
            min(5.0, fit["HillSlope"] + slope_span),
            101,
        )
        fit, error = search(ec50_values, slope_values)

    if fit["Top"] - fit["Bottom"] < 1e-6:
        return None, "Fitted response does not increase with dose."
    fit["RMSE"] = float(np.sqrt(error / doses.size))
    return fit, "Fit successful (bounded NumPy grid search)."


def analyze_scenes(
    metadata: CziMetadata | OmeZarrPlate,
    scene_arrays: list[Any] | None,
    scene_wells: dict[int, str],
    channel_indices: dict[str, int],
    pixel_spacing_um: tuple[float, float],
    dimensions: Any,
    min_nucleus_area_px: int,
    min_nucleus_distance_px: int,
    ratio_threshold: float,
    ring_width_um: float | None,
    ring_width_px: float | None,
    plate_layout: dict[str, dict[str, Any]],
    segmentation_scene: int | None = None,
    progress_callback: Callable[[int, int], None] | None = None,
    field_reader: Callable[[int], Any] | None = None,
    threshold_method: ThresholdMethod = "otsu",
) -> AssayResults:
    """Analyze scene arrays or load mapped fields on demand via field_reader.

    Args:
        metadata: CZI or OME-Zarr metadata for the HCS plate.
        scene_arrays: In-memory scene arrays, or None when using field_reader.
        scene_wells: Mapping from stored scene indices to canonical well names.
        channel_indices: EGFP and DAPI positions within each channel axis.
        pixel_spacing_um: Physical pixel size in (Y, X) order.
        dimensions: Scene dimension description used in validation errors.
        min_nucleus_area_px: Minimum retained nucleus area in pixels.
        min_nucleus_distance_px: Minimum watershed peak separation in pixels.
        ratio_threshold: Nucleus/ring ratio above which a cell is positive.
        ring_width_um: Ring width in micrometers, or None for pixel units.
        ring_width_px: Ring width in pixels, or None for micrometer units.
        plate_layout: Well assignments for drug, dose, unit, and control values.
        segmentation_scene: Optional stored scene index used for the preview.
        progress_callback: Optional callback receiving processed and total scenes.
        field_reader: Optional callback loading a scene by stored scene index.
        threshold_method: Global DAPI threshold method.

    Returns:
        Cell measurements, well summaries, dose-response data, Hill fits,
        EC50 results, segmentation preview data, and the processed-field count.

    Raises:
        ValueError: If neither or both scene sources are provided, metadata are
            missing HCS/channel information, or scene and channel data are invalid.
    """
    if threshold_method not in THRESHOLD_METHODS:
        raise ValueError(f"Unsupported threshold method: {threshold_method}")
    if metadata.hcs is None:
        raise ValueError("No HCS plate is available for analysis.")
    if (scene_arrays is None) == (field_reader is None):
        raise ValueError("Provide exactly one of scene_arrays or field_reader.")
    scene_indices = (
        list(range(len(scene_arrays)))
        if scene_arrays is not None
        else sorted(scene_wells)
    )
    scene_count = len(scene_indices)
    if segmentation_scene is not None and (
        segmentation_scene not in scene_indices or segmentation_scene not in scene_wells
    ):
        raise ValueError(
            f"Segmentation scene {segmentation_scene} is unavailable or has no well assignment; "
            "choose a mapped zero-based stored scene index."
        )
    egfp_index = channel_indices["EGFP"]
    dapi_index = channel_indices["DAPI"]
    cells_by_well: dict[str, list[dict[str, Any]]] = {
        well.canonical_name: [] for well in metadata.hcs.wells
    }
    scene_indices_by_well = {name: [] for name in cells_by_well}
    thresholds_by_well = {name: [] for name in cells_by_well}
    cell_rows: list[dict[str, Any]] = []
    segmentation_example = None

    for completed, scene_index in enumerate(scene_indices, start=1):
        well_name = scene_wells.get(scene_index)
        if well_name is None:
            if progress_callback is not None:
                progress_callback(completed, scene_count)
            continue
        # Both readers enter the same processing path. The callback reads one
        # HCS field now; the array path computes its lazy scene below.
        if field_reader is not None:
            scene_array = field_reader(scene_index)
        else:
            assert scene_arrays is not None
            scene_array = scene_arrays[scene_index]
        if scene_array.sizes.get("C", 0) <= max(egfp_index, dapi_index):
            raise ValueError(
                f"Scene {scene_index} does not contain both assay channels."
            )

        field = (
            scene_array.compute()
            if hasattr(scene_array.data, "compute")
            else scene_array
        )
        egfp = np.asarray(
            field.isel(C=egfp_index).squeeze(drop=True).values,
            dtype=np.float64,
        )
        dapi = np.asarray(
            field.isel(C=dapi_index).squeeze(drop=True).values,
            dtype=np.float64,
        )
        if egfp.ndim != 2 or dapi.ndim != 2 or egfp.shape != dapi.shape:
            raise ValueError(
                f"Expected matching 2D channel planes in scene {scene_index}; "
                f"got EGFP {egfp.shape} and DAPI {dapi.shape} "
                f"(axes {dimensions})."
            )

        nuclei, dapi_threshold = segment_nuclei(
            dapi,
            min_area_px=min_nucleus_area_px,
            min_distance_px=min_nucleus_distance_px,
            threshold_method=threshold_method,
        )
        rings = make_ring_labels(
            nuclei,
            ring_width_um,
            pixel_spacing_um,
            ring_width_px,
        )
        thresholds_by_well[well_name].append(dapi_threshold)
        scene_indices_by_well[well_name].append(scene_index)
        if scene_index == segmentation_scene or (
            segmentation_scene is None and nuclei.any() and segmentation_example is None
        ):
            channel_info = metadata.channelinfo
            if channel_info is None:
                raise ValueError(
                    "Channel metadata are unavailable for the segmentation preview."
                )
            segmentation_example = (
                dapi.copy(),
                nuclei.copy(),
                rings.copy(),
                well_name,
                scene_index,
                dapi_threshold,
                _channel_composite(
                    [egfp, dapi],
                    [channel_info.colors[index] for index in (egfp_index, dapi_index)],
                ),
            )
        scene_rows = measure_scene_objects(
            egfp,
            nuclei,
            rings,
            pixel_spacing_um,
            well_name,
            scene_index,
            dapi_threshold,
        )
        cell_rows.extend(scene_rows)
        cells_by_well[well_name].extend(scene_rows)
        if progress_callback is not None:
            progress_callback(completed, scene_count)
        elif completed % 12 == 0 or completed == scene_count:
            LOGGER.info("Processed %d/%d fields", completed, scene_count)

    cell_columns = [
        "Well",
        "SceneIndex",
        "ObjectID",
        "NucleusAreaPx",
        "NucleusAreaUm2",
        "RingAreaPx",
        "MeanIntNuc",
        "MeanIntRing",
        "TranslocationRatio",
        "DapiThreshold",
    ]
    cell_table = pd.DataFrame(cell_rows, columns=cell_columns)
    well_table = summarize_wells(
        metadata,
        cells_by_well,
        scene_indices_by_well,
        thresholds_by_well,
        ratio_threshold,
        ring_width_um,
        ring_width_px,
        plate_layout,
    )
    dose_table = dose_response_table(cell_table, well_table, ratio_threshold)

    fits: dict[str, tuple[dict[str, float] | None, str]] = {}
    ec50_rows: list[dict[str, Any]] = []
    for (drug, unit), data in dose_table.groupby(["Drug", "DoseUnit"], sort=False):
        fit, message = fit_hill(
            data["Dose"].to_numpy(dtype=float),
            data["FractionAboveThreshold"].to_numpy(dtype=float),
        )
        fits[str(drug)] = (fit, message)
        ec50_rows.append(
            {
                "Drug": drug,
                "DoseUnit": unit,
                "EC50": fit["EC50"] if fit else np.nan,
                "Bottom": fit["Bottom"] if fit else np.nan,
                "Top": fit["Top"] if fit else np.nan,
                "HillSlope": fit["HillSlope"] if fit else np.nan,
                "RMSE": fit["RMSE"] if fit else np.nan,
                "FitStatus": "success" if fit else "unavailable",
                "FitMessage": message,
            }
        )

    return AssayResults(
        cell_table=cell_table,
        well_table=well_table,
        dose_table=dose_table,
        fits=fits,
        ec50_table=pd.DataFrame(ec50_rows),
        segmentation_example=segmentation_example,
        fields_processed=sum(
            len(indices) for indices in scene_indices_by_well.values()
        ),
    )
