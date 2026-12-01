"""Local per-cell incidence-angle extrema from an eyebox field sweep.

For every detector cell, this report selects sampled projector fields whose
locally averaged flux passes the same global relative-intensity threshold used
by :mod:`apollo14.eyebox_hit_angles`.  It then reports the minimum and maximum
stored nominal incidence angle among those fields.  Its two-dimensional
angular plots use the signed detector-local components of the nominal arrival
direction at the eyebox plane.  Projector FOV coordinates are not used as
incidence angles.
"""

from __future__ import annotations

import base64
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from apollo14.export.zemax.reporting.html_plotting import REPORT_LAYOUT_VERSION
from apollo14.eyebox_hit_angles import (
    DEFAULT_THRESHOLD_PERCENT,
    EyeboxHitAngleAnalysis,
)
from apollo14.eyebox_incidence_extrema_template import HTML_TEMPLATE

SCHEMA = "apollo14.eyebox_incidence_extrema"
SCHEMA_VERSION = 1
REPORT_NAME = "eyebox_incidence_extrema"
REPORT_TITLE = "Incidence-angle range by eyebox position"
ANGLE_BIN_WIDTH_DEG = 1.0
_THRESHOLD_TOLERANCE = 1.0e-20


@dataclass(frozen=True)
class CellIncidenceExtrema:
    """Minimum, maximum, and qualifying-field count for every detector cell."""

    minimum_deg: np.ndarray
    maximum_deg: np.ndarray
    qualifying_field_count: np.ndarray
    threshold_percent: float
    threshold_intensity: float

    def __post_init__(self) -> None:
        shape = self.minimum_deg.shape
        if self.maximum_deg.shape != shape or self.qualifying_field_count.shape != shape:
            raise ValueError("All cell-incidence arrays must have the same shape.")


def incidence_extrema_by_cell(
    analysis: EyeboxHitAngleAnalysis,
    minimum_relative_intensity_percent: float,
) -> CellIncidenceExtrema:
    """Calculate angle extrema for fields passing the intensity threshold per cell."""
    if analysis.incidence_reference is None:
        raise ValueError("A nominal incidence-angle reference is required.")

    threshold_percent = _threshold_percent(minimum_relative_intensity_percent)
    threshold_intensity = analysis.maximum_spatial_intensity * threshold_percent / 100.0
    intensity = analysis.spatial_intensity
    qualifies = (intensity > 0.0) & (
        intensity + _THRESHOLD_TOLERANCE >= threshold_intensity
    )
    angles = np.asarray(
        analysis.incidence_reference.values_deg,
        dtype=np.float64,
    )[:, np.newaxis, np.newaxis]
    counts = np.count_nonzero(qualifies, axis=0).astype(np.uint16, copy=False)
    minimum = np.min(np.where(qualifies, angles, np.inf), axis=0)
    maximum = np.max(np.where(qualifies, angles, -np.inf), axis=0)
    missing = counts == 0
    minimum[missing] = np.nan
    maximum[missing] = np.nan
    for values in (minimum, maximum, counts):
        values.setflags(write=False)
    return CellIncidenceExtrema(
        minimum_deg=minimum,
        maximum_deg=maximum,
        qualifying_field_count=counts,
        threshold_percent=threshold_percent,
        threshold_intensity=threshold_intensity,
    )


def write_eyebox_incidence_extrema_report(
    analysis: EyeboxHitAngleAnalysis,
    output_directory: str | Path,
    *,
    source_npz_path: str | Path | None = None,
    source_metadata_path: str | Path | None = None,
    source_incidence_path: str | Path | None = None,
    source_prescription_path: str | Path | None = None,
    source_hit_angle_report_path: str | Path | None = None,
) -> dict[str, Path]:
    """Write a self-contained local HTML report and its compact JSON metadata."""
    if analysis.incidence_reference is None:
        raise ValueError("A nominal incidence-angle reference is required.")

    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    html_path = output_directory / "index.html"
    json_path = output_directory / "report.json"
    files = {
        "html": html_path.name,
        "json": json_path.name,
        "source_npz": _relative_file_link(source_npz_path, output_directory),
        "source_metadata": _relative_file_link(source_metadata_path, output_directory),
        "source_incidence_angles": _relative_file_link(
            source_incidence_path, output_directory
        ),
        "source_prescription": _relative_file_link(
            source_prescription_path, output_directory
        ),
        "source_hit_angle_report": _relative_file_link(
            source_hit_angle_report_path, output_directory
        ),
    }

    payload = _report_payload(analysis, include_intensity=False)
    payload["files"] = files
    json_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    browser_payload = _report_payload(analysis, include_intensity=True)
    browser_payload["files"] = files
    serialized = json.dumps(
        browser_payload,
        separators=(",", ":"),
        allow_nan=False,
    ).replace("</", "<\\/")
    page = HTML_TEMPLATE.replace(
        "__REPORT_LAYOUT_VERSION__", REPORT_LAYOUT_VERSION
    ).replace("__EYEBOX_INCIDENCE_EXTREMA_DATA__", serialized)
    html_path.write_text(page, encoding="utf-8")
    return {"html": html_path.resolve(), "json": json_path.resolve()}


def _report_payload(
    analysis: EyeboxHitAngleAnalysis,
    *,
    include_intensity: bool,
) -> dict[str, Any]:
    """Build shared JSON data for the metadata file and interactive page."""
    payload = analysis.report_payload(include_flux=False)
    payload["schema"] = SCHEMA
    payload["schema_version"] = SCHEMA_VERSION
    payload["title"] = f"{REPORT_TITLE} — {analysis.response.detector_label} detector"
    payload["angle_definition"] = {
        "name": "nominal_incident_ray_direction_at_eyebox",
        "components": ["detector_local_incidence_x_deg", "detector_local_incidence_y_deg"],
        "unit": "degree",
        "interpolation_used": False,
        "description": (
            "Signed detector-local components of the nominal ray direction at "
            "the eyebox plane."
        ),
    }
    payload["incidence_angle"]["spatial_statistic"] = (
        "cellwise minimum and maximum across sampled fields passing the selected "
        "local-intensity threshold"
    )
    payload["extrema_definition"] = {
        "minimum": "lowest nominal incidence angle among qualifying sampled fields",
        "maximum": "highest nominal incidence angle among qualifying sampled fields",
        "span": "maximum minus minimum nominal incidence angle in each populated cell",
        "qualification": (
            "positive local mean intensity and local mean / global maximum >= threshold"
        ),
        "interpolation_used": False,
        "individual_ray_records_embedded": False,
        "angle_source": "stored nominal incidence angle for each sampled field",
    }
    payload["intensity_display"] = {
        "available_units": ["relative_percent", "absolute_local_mean_flux"],
        "relative_reference": "global maximum local mean intensity",
    }
    angular_coordinates = _incident_angles_2d(analysis)
    payload["angular_coordinates_2d"] = angular_coordinates
    payload["angular_distribution_2d"] = {
        "bin_width_deg": ANGLE_BIN_WIDTH_DEG,
        "horizontal_coordinate": "eyebox_local_incidence_x",
        "vertical_coordinate": "eyebox_local_incidence_y",
        "component_source": angular_coordinates["source"],
        "weight": "qualifying local mean intensity",
        "total_scope": "all qualifying detector cells and sampled fields",
        "selected_cell_scope": "qualifying sampled fields at one detector cell",
        "relative_normalization": "sum of qualifying intensity in the displayed scope",
        "relation_to_spatial_maps": (
            "Spatial maps use the magnitude of the same incident direction relative "
            "to the eyebox normal; angular maps place its signed detector-local x "
            "component horizontally and y component vertically."
        ),
    }

    default_extrema = incidence_extrema_by_cell(
        analysis,
        DEFAULT_THRESHOLD_PERCENT,
    )
    counts = default_extrema.qualifying_field_count
    populated = counts > 0
    payload["summary"]["default_threshold_percent"] = DEFAULT_THRESHOLD_PERCENT
    payload["summary"]["default_populated_cell_count"] = int(np.count_nonzero(populated))
    payload["summary"]["default_maximum_fields_per_cell"] = int(
        np.max(counts, initial=0)
    )
    payload["summary"]["default_selected_cell"] = _default_selected_cell(
        analysis,
        default_extrema,
    )

    payload["intensity"]["encoding"] = (
        "base64" if include_intensity else "derived_from_source_position_space_npz"
    )
    if include_intensity:
        little_endian = np.asarray(analysis.spatial_intensity, dtype="<f8", order="C")
        payload["intensity"]["data_base64"] = base64.b64encode(
            little_endian.tobytes(order="C")
        ).decode("ascii")
    return payload


def _default_selected_cell(
    analysis: EyeboxHitAngleAnalysis,
    extrema: CellIncidenceExtrema,
) -> dict[str, Any]:
    """Choose a representative cell reached by the most qualifying fields.

    Selecting the strongest point in the whole cube can choose a detector edge
    illuminated by only a narrow angle range.  This report is about angular
    coverage, so its initial cell instead maximizes the qualifying-field count
    at the default threshold.  Equal-count cells are resolved by proximity to
    the detector center, then by their total qualifying intensity.
    """
    counts = extrema.qualifying_field_count
    maximum_count = int(np.max(counts, initial=0))
    candidates = np.argwhere(counts == maximum_count)
    if not len(candidates):
        candidates = np.asarray([[counts.shape[0] // 2, counts.shape[1] // 2]])

    qualifies = (analysis.spatial_intensity > 0.0) & (
        analysis.spatial_intensity + _THRESHOLD_TOLERANCE
        >= extrema.threshold_intensity
    )
    qualifying_intensity = np.sum(
        np.where(qualifies, analysis.spatial_intensity, 0.0),
        axis=0,
        dtype=np.float64,
    )
    x_values = analysis.response.pixel_x_center_mm
    y_values = analysis.response.pixel_y_center_mm
    center_x = float((x_values[0] + x_values[-1]) / 2.0)
    center_y = float((y_values[0] + y_values[-1]) / 2.0)

    y_index, x_index = min(
        ((int(indices[0]), int(indices[1])) for indices in candidates),
        key=lambda indices: (
            (float(x_values[indices[1]]) - center_x) ** 2
            + (float(y_values[indices[0]]) - center_y) ** 2,
            -float(qualifying_intensity[indices]),
            indices,
        ),
    )
    return {
        "pixel_x_index": x_index,
        "pixel_y_index": y_index,
        "pixel_x_mm": float(x_values[x_index]),
        "pixel_y_mm": float(y_values[y_index]),
        "qualifying_field_count": int(counts[y_index, x_index]),
        "selection": "maximum qualifying-field coverage at the default threshold",
    }


def _incident_angles_2d(
    analysis: EyeboxHitAngleAnalysis,
) -> dict[str, Any]:
    """Return signed components of the ray direction at the eyebox plane."""
    reference = analysis.incidence_reference
    if reference is None or not reference.has_local_components:
        raise ValueError(
            "The 2D angular plots require detector-local incident direction "
            "components at the eyebox plane."
        )
    # Match the spatial plots: detector-local x is horizontal and y is vertical.
    # Keep this mapping explicit so plot orientation does not depend on projector axes.
    horizontal_values = np.asarray(reference.local_x_deg, dtype=np.float64)
    vertical_values = np.asarray(reference.local_y_deg, dtype=np.float64)
    component_provenance = reference.provenance.get("local_incidence_components")
    component_source = (
        component_provenance.get("kind")
        if isinstance(component_provenance, dict)
        else "stored_local_trace_components"
    )
    return {
        "source": component_source,
        "coordinate_definition": (
            "atan2(incident ray projected on detector-local axis, absolute "
            "projection on detector normal)"
        ),
        "horizontal_component": "detector_local_incidence_x_deg",
        "vertical_component": "detector_local_incidence_y_deg",
        "horizontal_label": "Eyebox incidence x (°)",
        "vertical_label": "Eyebox incidence y (°)",
        "local_x_world": list(reference.local_x_world),
        "local_y_world": list(reference.local_y_world),
        "horizontal_by_field_deg": horizontal_values.tolist(),
        "vertical_by_field_deg": vertical_values.tolist(),
        "horizontal_minimum_deg": float(np.min(horizontal_values)),
        "horizontal_maximum_deg": float(np.max(horizontal_values)),
        "vertical_minimum_deg": float(np.min(vertical_values)),
        "vertical_maximum_deg": float(np.max(vertical_values)),
    }


def _threshold_percent(value: Any) -> float:
    try:
        threshold = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("Relative intensity threshold must be between 0 and 100 percent.") from error
    if not np.isfinite(threshold) or not 0.0 <= threshold <= 100.0:
        raise ValueError("Relative intensity threshold must be between 0 and 100 percent.")
    return threshold


def _relative_file_link(path: str | Path | None, output_directory: Path) -> str | None:
    if path is None:
        return None
    resolved = Path(path).resolve()
    try:
        return Path(os.path.relpath(resolved, output_directory.resolve())).as_posix()
    except ValueError:
        return resolved.as_uri()


__all__ = [
    "ANGLE_BIN_WIDTH_DEG",
    "REPORT_NAME",
    "REPORT_TITLE",
    "CellIncidenceExtrema",
    "incidence_extrema_by_cell",
    "write_eyebox_incidence_extrema_report",
]
