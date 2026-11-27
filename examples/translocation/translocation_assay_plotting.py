"""Plot and analysis-output writers for translocation assays."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from translocation_assay_analysis import hill_4pl
from translocation_assay_core import AssayResults, LOGGER, PlotBackend
from translocation_assay_segmentation import _segmentation_edges



def _plate_values(well_table: pd.DataFrame, column: str) -> dict[str, float]:
    """Convert a well-table column to a plate coordinate-to-value mapping."""
    values: dict[str, float] = {}
    for well_path, value in zip(
        well_table["WellPath"], well_table[column], strict=True
    ):
        row, well_column = str(well_path).split("/")
        values[f"{row}/{int(well_column)}"] = (
            float(value) if pd.notna(value) else float("nan")
        )
    return values


def _save_heatmaps_plotly(well_table: pd.DataFrame, output_dir: Path) -> None:
    """Write Plotly object-count and translocation-ratio heatmaps."""
    import plotly.graph_objects as go

    heatmaps = (
        (
            "NumberOfObjects",
            "Objects per well",
            "Number of objects",
            ".0f",
            "heatmap_number_of_objects.html",
        ),
        (
            "MedianTranslocationRatio",
            "Median EGFP nucleus/ring ratio per well",
            "TranslocationRatio",
            ".2f",
            "heatmap_translocation_ratio.html",
        ),
    )
    rows = list("ABCDEFGH")
    columns = list(range(1, 13))
    for column, title, parameter, number_format, filename in heatmaps:
        values = _plate_values(well_table, column)
        matrix = [
            [values.get(f"{row}/{col}", float("nan")) for col in columns]
            for row in rows
        ]
        annotations = [
            [
                "" if not np.isfinite(value) else f"{value:{number_format}}"
                for value in row
            ]
            for row in matrix
        ]
        figure = go.Figure(
            data=go.Heatmap(
                z=matrix,
                x=columns,
                y=rows,
                text=annotations,
                texttemplate="%{text}",
                colorscale="Viridis",
                colorbar={"title": parameter},
                hovertemplate=f"Well %{{y}}%{{x}}<br>{parameter}: %{{z}}<extra></extra>",
            )
        )
        figure.update_layout(
            title=title,
            xaxis_title="Column",
            yaxis_title="Row",
            yaxis_autorange="reversed",
            width=1200,
            height=650,
        )
        figure.write_html(
            output_dir / filename, include_plotlyjs="directory", auto_open=False
        )


def _save_heatmaps_seaborn(well_table: pd.DataFrame, output_dir: Path) -> None:
    """Write seaborn object-count and translocation-ratio heatmaps."""
    import matplotlib.pyplot as plt

    from czitools.analysis_tools.plotting import create_well_plate_heatmap

    heatmaps = (
        (
            "NumberOfObjects",
            "Objects per well",
            "Number of objects",
            ".0f",
            "heatmap_number_of_objects.png",
        ),
        (
            "MedianTranslocationRatio",
            "Median EGFP nucleus/ring ratio per well",
            "TranslocationRatio",
            ".2f",
            "heatmap_translocation_ratio.png",
        ),
    )
    for column, title, parameter, number_format, filename in heatmaps:
        figure = create_well_plate_heatmap(
            _plate_values(well_table, column),
            num_rows=8,
            num_cols=12,
            title=title,
            parameter=parameter,
            cmap="viridis",
            figsize=(12, 6),
            annot=True,
            fmt=number_format,
        )
        figure.savefig(output_dir / filename, dpi=180, bbox_inches="tight")
        plt.close(figure)


def save_heatmaps(
    well_table: pd.DataFrame,
    output_dir: Path,
    backend: PlotBackend,
) -> None:
    """Write well-plate heatmaps using the selected visualization backend.

    Args:
        well_table: One-row-per-well summary values.
        output_dir: Directory in which to write heatmap output.
        backend: Plotting backend: "plotly" or "seaborn".

    Raises:
        ValueError: If backend is unsupported.
    """
    if backend == "plotly":
        _save_heatmaps_plotly(well_table, output_dir)
    elif backend == "seaborn":
        _save_heatmaps_seaborn(well_table, output_dir)
    else:
        raise ValueError(f"Unsupported plot backend: {backend}")


def save_segmentation_example(
    dapi: np.ndarray,
    nuclei: np.ndarray,
    rings: np.ndarray,
    well_name: str,
    scene_index: int,
    dapi_threshold: float,
    composite: np.ndarray,
    ring_width_label: str,
    output_dir: Path,
    backend: PlotBackend,
) -> None:
    """Save a microfilm channel composite and its segmentation overlay.

    Args:
        dapi: DAPI image used to verify that the example contains finite data.
        nuclei: Sequential nucleus label image.
        rings: Nucleus-associated ring label image.
        well_name: Canonical name of the example well.
        scene_index: Zero-based stored scene index.
        dapi_threshold: Scalar DAPI threshold used for segmentation.
        composite: RGB channel composite to display beside the overlay.
        ring_width_label: Human-readable ring width for plot titles.
        output_dir: Directory in which to write the example plot.
        backend: Plotting backend: "plotly" or "seaborn".

    Raises:
        ValueError: If backend is unsupported.
    """
    valid = dapi[np.isfinite(dapi)]
    if not valid.size:
        LOGGER.warning("Skipping segmentation example because DAPI is empty")
        return
    nucleus_edges, ring_edges = _segmentation_edges(nuclei, rings)

    if backend == "plotly":
        _save_segmentation_plotly(
            composite,
            nuclei,
            rings,
            nucleus_edges,
            ring_edges,
            well_name,
            scene_index,
            dapi_threshold,
            ring_width_label,
            output_dir,
        )
    elif backend == "seaborn":
        _save_segmentation_seaborn(
            composite,
            nuclei,
            rings,
            well_name,
            scene_index,
            dapi_threshold,
            ring_width_label,
            output_dir,
        )
    else:
        raise ValueError(f"Unsupported plot backend: {backend}")


def _save_segmentation_plotly(
    composite: np.ndarray,
    nuclei: np.ndarray,
    rings: np.ndarray,
    nucleus_edges: np.ndarray,
    ring_edges: np.ndarray,
    well_name: str,
    scene_index: int,
    dapi_threshold: float,
    ring_width_label: str,
    output_dir: Path,
) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    figure = make_subplots(
        rows=1,
        cols=2,
        subplot_titles=("EGFP + DAPI", "Nucleus and ring segmentation"),
    )
    for column in (1, 2):
        figure.add_trace(
            go.Image(
                z=composite,
                hoverinfo="skip",
            ),
            row=1,
            col=column,
        )
    figure.add_trace(
        go.Heatmap(
            z=np.where(rings > 0, 1.0, np.nan),
            colorscale=[[0, "rgba(255, 145, 0, 0.55)"], [1, "rgba(255, 145, 0, 0.55)"]],
            zmin=0,
            zmax=1,
            showscale=False,
            hoverinfo="skip",
            name="Ring area",
        ),
        row=1,
        col=2,
    )
    figure.add_trace(
        go.Heatmap(
            z=np.where(nuclei > 0, 1.0, np.nan),
            colorscale=[[0, "rgba(0, 220, 255, 0.65)"], [1, "rgba(0, 220, 255, 0.65)"]],
            zmin=0,
            zmax=1,
            showscale=False,
            hoverinfo="skip",
            name="Nucleus area",
        ),
        row=1,
        col=2,
    )
    for mask, color, name in (
        (ring_edges, "#ff9100", "Ring boundary"),
        (nucleus_edges, "#00dcff", "Nucleus boundary"),
    ):
        rows, columns = np.nonzero(mask)
        figure.add_trace(
            go.Scattergl(
                x=columns,
                y=rows,
                mode="markers",
                marker={"color": color, "size": 2},
                name=name,
                hoverinfo="skip",
            ),
            row=1,
            col=2,
        )
    height, width = nuclei.shape
    figure.update_xaxes(
        range=[-0.5, width - 0.5],
        autorange=False,
        showticklabels=False,
        showgrid=False,
        zeroline=False,
        constrain="domain",
    )
    figure.update_yaxes(
        range=[height - 0.5, -0.5],
        autorange=False,
        showticklabels=False,
        showgrid=False,
        zeroline=False,
        constrain="domain",
    )
    figure.update_yaxes(scaleanchor="x", scaleratio=1, row=1, col=1)
    figure.update_yaxes(scaleanchor="x2", scaleratio=1, row=1, col=2)
    figure.update_layout(
        title=(
            f"Segmentation example: well {well_name}, scene {scene_index}"
            f"<br><sup>{int(nuclei.max())} nuclei; DAPI threshold "
            f"{dapi_threshold:.3g}; ring width {ring_width_label}</sup>"
        ),
        width=1250,
        height=700,
        paper_bgcolor="black",
        plot_bgcolor="black",
        font={"color": "white"},
        margin={"t": 105, "b": 35},
        legend={"orientation": "h", "y": -0.08},
    )
    figure.write_html(
        output_dir / "segmentation_example.html",
        include_plotlyjs="directory",
        auto_open=False,
    )


def _save_segmentation_seaborn(
    composite: np.ndarray,
    nuclei: np.ndarray,
    rings: np.ndarray,
    well_name: str,
    scene_index: int,
    dapi_threshold: float,
    ring_width_label: str,
    output_dir: Path,
) -> None:
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(
        1, 2, figsize=(12, 6), constrained_layout=True, facecolor="black"
    )
    for axis in axes:
        axis.imshow(composite, interpolation="nearest")
        axis.set_facecolor("black")
        axis.set_axis_off()
        axis.set_aspect("equal")
    axes[0].set_title("EGFP + DAPI", color="white")
    axes[1].contour(rings > 0, levels=[0.5], colors=["#ff9100"], linewidths=0.7)
    axes[1].contour(nuclei > 0, levels=[0.5], colors=["#00a9c7"], linewidths=0.8)
    axes[1].set_title("Nucleus and ring segmentation", color="white")
    figure.suptitle(
        f"Segmentation example: well {well_name}, scene {scene_index}\n"
        f"{int(nuclei.max())} nuclei; DAPI threshold {dapi_threshold:.3g}; "
        f"ring width {ring_width_label}",
        color="white",
    )
    figure.savefig(
        output_dir / "segmentation_example.png", dpi=180, bbox_inches="tight"
    )
    plt.close(figure)


def _normalized_responses(
    responses: np.ndarray,
    fit: dict[str, float] | None,
) -> np.ndarray:
    """Normalize dose-response values to the interval from zero to one.

    Args:
        responses: Finite or non-finite response values to normalize.
        fit: Successful fitted parameters; None uses the observed response range.

    Returns:
        An array matching ``responses.shape``. Non-finite values remain NaN;
        valid values are clipped to [0, 1] when fitting a model.
    """
    finite = np.isfinite(responses)
    normalized = np.full(responses.shape, np.nan)

    if fit is not None and fit["Top"] > fit["Bottom"]:
        normalized[finite] = np.clip(
            (responses[finite] - fit["Bottom"]) / (fit["Top"] - fit["Bottom"]),
            0.0,
            1.0,
        )
    elif finite.any() and np.ptp(responses[finite]) > 0:
        normalized[finite] = (responses[finite] - np.min(responses[finite])) / np.ptp(
            responses[finite]
        )

    return normalized


def save_dose_response_plot(
    dose_table: pd.DataFrame,
    fits: dict[str, tuple[dict[str, float] | None, str]],
    output_dir: Path,
    backend: PlotBackend,
) -> None:
    """Write raw and normalized dose-response panels on logarithmic axes.

    Args:
        dose_table: Dose-response summary grouped by drug and dose unit.
        fits: Hill-fit parameters and status messages keyed by drug name.
        output_dir: Directory in which to write the output plot.
        backend: Plotting backend: "plotly" or "seaborn".

    Raises:
        ValueError: If backend is unsupported.
    """
    if backend == "plotly":
        _save_dose_response_plotly(dose_table, fits, output_dir)
    elif backend == "seaborn":
        _save_dose_response_seaborn(dose_table, fits, output_dir)
    else:
        raise ValueError(f"Unsupported plot backend: {backend}")


def _save_dose_response_plotly(
    dose_table: pd.DataFrame,
    fits: dict[str, tuple[dict[str, float] | None, str]],
    output_dir: Path,
) -> None:
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    groups = list(dose_table.groupby(["Drug", "DoseUnit"], sort=False))
    if not groups:
        LOGGER.warning("No dose-response groups; skipping dose-response plot")
        return
    figure = make_subplots(
        rows=len(groups),
        cols=2,
        subplot_titles=[
            title
            for (drug, _), _ in groups
            for title in (f"Dose-Response {drug}", f"Dose-Response {drug} (normalized)")
        ],
        vertical_spacing=min(0.17, 0.5 / len(groups)),
        horizontal_spacing=0.12,
    )
    for row, ((drug, unit), data) in enumerate(groups, start=1):
        data = data.sort_values("Dose")
        doses = data["Dose"].to_numpy(dtype=float)
        responses = data["FractionAboveThreshold"].to_numpy(dtype=float)
        fit, message = fits[str(drug)]
        normalized = _normalized_responses(responses, fit)
        figure.add_trace(
            go.Scatter(
                x=doses,
                customdata=doses,
                y=responses,
                mode="markers+lines",
                marker={"color": "#1976bd", "size": 8},
                line={"color": "#1976bd", "width": 2},
                hovertemplate=(
                    f"{drug}<br>Dose: %{{customdata:g}} {unit}<br>Fraction: %{{y:.3f}}<extra></extra>"
                ),
                showlegend=False,
            ),
            row=row,
            col=1,
        )
        if fit is not None:
            fit_doses = np.geomspace(float(doses.min()), float(doses.max()), 250)
            fit_response = hill_4pl(
                fit_doses,
                fit["Bottom"],
                fit["Top"],
                fit["EC50"],
                fit["HillSlope"],
            )
            figure.add_trace(
                go.Scatter(
                    x=doses,
                    customdata=doses,
                    y=normalized,
                    mode="markers+lines",
                    marker={"color": "#111111", "size": 8},
                    line={"color": "#111111", "width": 2},
                    showlegend=False,
                ),
                row=row,
                col=2,
            )
            figure.add_trace(
                go.Scatter(
                    x=fit_doses,
                    customdata=fit_doses,
                    y=(fit_response - fit["Bottom"]) / (fit["Top"] - fit["Bottom"]),
                    mode="lines",
                    line={"color": "#e32219", "width": 2},
                    showlegend=False,
                ),
                row=row,
                col=2,
            )
            figure.add_shape(
                type="line",
                xref="x domain",
                x0=0,
                x1=1,
                y0=0.5,
                y1=0.5,
                line={"color": "#e32219", "dash": "dash", "width": 1.5},
                row=row,
                col=2,
            )
            label_dose = max(
                float(doses[1]),
                min(fit["EC50"] * 2.5, float(doses[-1]) * 0.8),
            )
            figure.add_annotation(
                x=float(np.log10(label_dose)),
                y=0.08,
                text=f"<b>EC50 = {fit['EC50']:.3g} {unit}</b>",
                showarrow=False,
                font={"color": "#e32219", "size": 18},
                row=row,
                col=2,
            )
        else:
            if np.isfinite(normalized).any():
                figure.add_trace(
                    go.Scatter(
                        x=doses,
                        customdata=doses,
                        y=normalized,
                        mode="markers+lines",
                        marker={"color": "#111111", "size": 8},
                        line={"color": "#111111", "width": 2},
                        showlegend=False,
                    ),
                    row=row,
                    col=2,
                )
            figure.add_annotation(
                text=f"EC50 unavailable: {message}",
                xref="x domain",
                yref="y domain",
                x=0.5,
                y=0.95,
                showarrow=False,
                font={"color": "#e32219", "size": 12},
                row=row,
                col=2,
            )
        for column in (1, 2):
            figure.update_xaxes(
                type="log",
                tickmode="array",
                tickvals=doses,
                ticktext=[f"{dose:g}" for dose in doses],
                range=[float(np.log10(doses.min())), float(np.log10(doses.max()))],
                title_text=f"Dose ({unit})",
                showgrid=True,
                row=row,
                col=column,
            )
            figure.update_yaxes(range=[-0.05, 1.05], showgrid=True, row=row, col=column)
        figure.update_yaxes(
            title_text="Fraction of cells with TranslocationRatio >= 2.0",
            row=row,
            col=1,
        )
        figure.update_yaxes(title_text="Normalized fraction (response)", row=row, col=2)
    figure.update_layout(
        title="Dose-response curves and EC50 fits",
        width=1200,
        height=400 * len(groups),
        hovermode="closest",
        margin={"t": 100, "b": 55, "l": 90, "r": 35},
    )
    figure.write_html(
        output_dir / "dose_response_ec50.html",
        include_plotlyjs="directory",
        auto_open=False,
    )


def _save_dose_response_seaborn(
    dose_table: pd.DataFrame,
    fits: dict[str, tuple[dict[str, float] | None, str]],
    output_dir: Path,
) -> None:
    import matplotlib.pyplot as plt
    import seaborn as sns

    groups = list(dose_table.groupby(["Drug", "DoseUnit"], sort=False))
    if not groups:
        LOGGER.warning("No dose-response groups; skipping dose-response plot")
        return
    figure, axes = plt.subplots(
        len(groups),
        2,
        figsize=(12, 4 * len(groups)),
        constrained_layout=True,
        squeeze=False,
    )
    for row, ((drug, unit), data) in enumerate(groups):
        data = data.sort_values("Dose")
        doses = data["Dose"].to_numpy(dtype=float)
        responses = data["FractionAboveThreshold"].to_numpy(dtype=float)
        fit, message = fits[str(drug)]
        normalized = _normalized_responses(responses, fit)
        raw_axis, normalized_axis = axes[row]
        sns.lineplot(
            x=doses,
            y=responses,
            marker="o",
            errorbar=None,
            color="#1976bd",
            ax=raw_axis,
        )
        sns.lineplot(
            x=doses,
            y=normalized,
            marker="o",
            errorbar=None,
            color="#111111",
            ax=normalized_axis,
        )
        if fit is not None:
            fit_doses = np.geomspace(float(doses.min()), float(doses.max()), 250)
            fit_response = hill_4pl(
                fit_doses,
                fit["Bottom"],
                fit["Top"],
                fit["EC50"],
                fit["HillSlope"],
            )
            sns.lineplot(
                x=fit_doses,
                y=(fit_response - fit["Bottom"]) / (fit["Top"] - fit["Bottom"]),
                color="#e32219",
                ax=normalized_axis,
            )
            normalized_axis.axhline(0.5, color="#e32219", linestyle="--")
            normalized_axis.text(
                0.04,
                0.08,
                f"EC50 = {fit['EC50']:.3g} {unit}",
                color="#e32219",
                transform=normalized_axis.transAxes,
            )
        else:
            normalized_axis.text(
                0.04,
                0.92,
                f"EC50 unavailable: {message}",
                color="#e32219",
                transform=normalized_axis.transAxes,
                va="top",
            )
        for axis in (raw_axis, normalized_axis):
            axis.set_xscale("log")
            axis.set_xticks(doses, labels=[f"{dose:g}" for dose in doses])
            axis.minorticks_off()
            axis.set_ylim(-0.05, 1.05)
            axis.set_xlabel(f"Dose ({unit})")
            axis.grid(True, alpha=0.3)
        raw_axis.set_title(f"Dose-response {drug}")
        raw_axis.set_ylabel("Fraction above threshold")
        normalized_axis.set_title(f"Dose-response {drug} (normalized)")
        normalized_axis.set_ylabel("Normalized fraction (response)")
    figure.suptitle("Dose-response curves and EC50 fits")
    figure.savefig(output_dir / "dose_response_ec50.png", dpi=180, bbox_inches="tight")
    plt.close(figure)


def write_analysis_outputs(
    results: AssayResults,
    output_dir: Path,
    parameters: dict[str, Any],
    plot_backend: PlotBackend,
) -> None:
    """Write result tables, selected plots, and analysis parameters.

    Args:
        results: Complete assay measurements, fits, and optional preview data.
        output_dir: Destination directory for tables, plots, and JSON parameters.
        parameters: Analysis settings to serialize as analysis_parameters.json.
        plot_backend: Plotting backend: "plotly" or "seaborn".

    Notes:
        The segmentation and dose-response plots are skipped only when their
        respective source data are unavailable.
    """
    LOGGER.info("Writing result tables to %s", output_dir)
    results.cell_table.to_csv(output_dir / "cell_measurements.csv", index=False)
    results.well_table.to_csv(output_dir / "well_summary.csv", index=False)
    results.dose_table.to_csv(output_dir / "dose_response_summary.csv", index=False)
    results.ec50_table.to_csv(output_dir / "ec50_results.csv", index=False)

    LOGGER.info("Writing plate heatmaps with %s", plot_backend)
    save_heatmaps(results.well_table, output_dir, plot_backend)
    if results.segmentation_example is not None:
        LOGGER.info("Writing example nucleus/ring segmentation plot")
        save_segmentation_example(
            *results.segmentation_example,
            parameters["RingWidthLabel"],
            output_dir,
            plot_backend,
        )
    else:
        LOGGER.warning("No nuclei were segmented; skipping segmentation example plot")
    LOGGER.info("Writing dose-response plot")
    save_dose_response_plot(
        results.dose_table,
        results.fits,
        output_dir,
        plot_backend,
    )

    with (output_dir / "analysis_parameters.json").open(
        "w", encoding="utf-8"
    ) as stream:
        json.dump(parameters, stream, indent=2)

    LOGGER.info(
        "Detected %d nuclei across %d wells",
        len(results.cell_table),
        len(results.well_table),
    )
    LOGGER.info("Wrote assay tables and plots to %s", output_dir)
    for row in results.ec50_table.to_dict(orient="records"):
        if row["FitStatus"] == "success":
            LOGGER.info(
                "%s EC50: %.4g %s",
                row["Drug"],
                row["EC50"],
                row["DoseUnit"],
            )
        else:
            LOGGER.warning("%s EC50 unavailable: %s", row["Drug"], row["FitMessage"])
