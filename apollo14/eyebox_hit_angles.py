"""Aggregate sampled projector-angle hits over an exported eyebox detector.

The Zemax position-space cube stores detector flux by sampled source field,
pixel row, and pixel column. This module preserves that complete spatial cube
and writes an offline eyebox map with a global relative-intensity threshold.
It answers where each *sampled nominal projector angle* delivers flux to the
eyebox. An optional sidecar adds the nominal intended-path incidence direction
for each collimated field. Individual Zemax ray directions remain unavailable
because they are not present in the copied detector-flux cube.
"""

from __future__ import annotations

import base64
import csv
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from apollo14.export.zemax.reporting.eyebox_hit_angles_template import HTML_TEMPLATE
from apollo14.export.zemax.reporting.html_plotting import REPORT_LAYOUT_VERSION
from apollo14.export.zemax.reporting.report_interactions import (
    json_for_script,
    with_report_interactions,
)
from apollo14.eyebox_overlap import PositionSpaceData
from apollo14.pixel_angular_response import AngularField, PixelAngularResponse

SCHEMA = "apollo14.eyebox_hit_angles"
SCHEMA_VERSION = 2
INCIDENCE_REFERENCE_SCHEMA = "apollo14.nominal_eyebox_incidence_angles"
INCIDENCE_REFERENCE_SCHEMA_VERSION = 1
REPORT_NAME = "eyebox_hit_angles"
REPORT_TITLE = "Projector angles that hit the eyebox"
DEFAULT_THRESHOLD_PERCENT = 50
THRESHOLD_STEP_PERCENT = 5
SPATIAL_WINDOW_FRACTION = 0.05


@dataclass(frozen=True)
class NominalIncidenceAngleReference:
    """One intended-path arrival angle per collimated projector field.

    The reference is intentionally separate from the detector-flux export.
    A ``.DDR``/position-space cube does not contain ray directions, while a
    local Apollo14 trace can still provide the nominal direction of each
    collimated field.  Keeping the provenance explicit prevents that nominal
    result from being mistaken for a per-ray Zemax measurement.
    """

    values_deg: tuple[float, ...]
    normal_world: tuple[float, float, float]
    provenance: dict[str, Any]
    local_x_deg: tuple[float, ...] | None = None
    local_y_deg: tuple[float, ...] | None = None
    local_x_world: tuple[float, float, float] | None = None
    local_y_world: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        values = tuple(float(value) for value in self.values_deg)
        if not values or any(not math.isfinite(value) or not 0.0 <= value <= 90.0 for value in values):
            raise ValueError("Nominal incidence angles must be finite values from 0 to 90 degrees.")

        normal = np.asarray(self.normal_world, dtype=np.float64)
        if normal.shape != (3,) or not np.all(np.isfinite(normal)):
            raise ValueError("Eyebox normal must contain three finite world-coordinate values.")
        length = float(np.linalg.norm(normal))
        if length <= 0.0:
            raise ValueError("Eyebox normal must be non-zero.")

        if not isinstance(self.provenance, dict):
            raise ValueError("Incidence-angle provenance must be a JSON object.")

        components = (self.local_x_deg, self.local_y_deg)
        if (components[0] is None) != (components[1] is None):
            raise ValueError("Local x/y incidence-angle components must be supplied together.")
        if components[0] is not None:
            local_x_deg = tuple(float(value) for value in components[0])
            local_y_deg = tuple(float(value) for value in components[1])
            if len(local_x_deg) != len(values) or len(local_y_deg) != len(values):
                raise ValueError(
                    "Local incidence-angle component counts must match the scalar angles."
                )
            if any(
                not math.isfinite(value) or not -90.0 < value < 90.0
                for value in (*local_x_deg, *local_y_deg)
            ):
                raise ValueError(
                    "Local incidence-angle components must be finite values between -90 and 90 degrees."
                )
            local_x_world, local_y_world = _validated_local_axes(
                self.local_x_world,
                self.local_y_world,
            )
        else:
            if self.local_x_world is not None or self.local_y_world is not None:
                raise ValueError(
                    "Local detector axes require local x/y incidence-angle components."
                )
            local_x_deg = local_y_deg = None
            local_x_world = local_y_world = None

        object.__setattr__(self, "values_deg", values)
        object.__setattr__(
            self,
            "normal_world",
            tuple(float(value) for value in normal / length),
        )
        object.__setattr__(self, "provenance", dict(self.provenance))
        object.__setattr__(self, "local_x_deg", local_x_deg)
        object.__setattr__(self, "local_y_deg", local_y_deg)
        object.__setattr__(self, "local_x_world", local_x_world)
        object.__setattr__(self, "local_y_world", local_y_world)

    @property
    def has_local_components(self) -> bool:
        """Return whether signed detector-local incidence coordinates are stored."""
        return self.local_x_deg is not None

    def as_dict(self) -> dict[str, Any]:
        """Return the report representation shared by JSON and HTML."""
        payload = {
            "available": True,
            "name": "nominal_intended_path_incidence_angle_to_eyebox_normal",
            "unit": "degree",
            "representation": "constant_per_sampled_field",
            "spatial_statistic": "local-intensity-weighted mean across sampled fields",
            "normal_world": list(self.normal_world),
            "values_by_field_deg": list(self.values_deg),
            "minimum_deg": min(self.values_deg),
            "maximum_deg": max(self.values_deg),
            "individual_ray_incidence_angles_available": False,
            "provenance": self.provenance,
        }
        if self.has_local_components:
            payload["local_direction_2d"] = {
                "available": True,
                "coordinate_definition": (
                    "atan2(ray propagation direction projected on the detector-local "
                    "axis, absolute projection on the detector normal)"
                ),
                "local_x_world": list(self.local_x_world),
                "local_y_world": list(self.local_y_world),
                "local_x_by_field_deg": list(self.local_x_deg),
                "local_y_by_field_deg": list(self.local_y_deg),
                "local_x_minimum_deg": min(self.local_x_deg),
                "local_x_maximum_deg": max(self.local_x_deg),
                "local_y_minimum_deg": min(self.local_y_deg),
                "local_y_maximum_deg": max(self.local_y_deg),
            }
        else:
            payload["local_direction_2d"] = {
                "available": False,
                "reason": "The incidence-angle sidecar stores scalar angles only.",
            }
        return payload


def load_nominal_incidence_angle_reference(
    path: str | Path,
    fields: tuple[AngularField, ...],
) -> NominalIncidenceAngleReference:
    """Load and align a nominal intended-path angle sidecar to report fields."""
    path = Path(path)
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError("Nominal incidence-angle data must be a JSON object.")
    if payload.get("schema") != INCIDENCE_REFERENCE_SCHEMA:
        raise ValueError(
            f"Nominal incidence-angle schema must be {INCIDENCE_REFERENCE_SCHEMA!r}."
        )
    if payload.get("schema_version") != INCIDENCE_REFERENCE_SCHEMA_VERSION:
        raise ValueError(
            "Unsupported nominal incidence-angle schema version: "
            f"{payload.get('schema_version')!r}."
        )

    raw_samples = payload.get("samples")
    if not isinstance(raw_samples, list):
        raise ValueError("Nominal incidence-angle data must contain a sample list.")
    samples_by_index: dict[int, dict[str, Any]] = {}
    for raw_sample in raw_samples:
        if not isinstance(raw_sample, dict):
            raise ValueError("Every nominal incidence-angle sample must be an object.")
        field_index = raw_sample.get("field_index")
        if isinstance(field_index, bool) or not isinstance(field_index, int):
            raise ValueError("Every nominal incidence-angle sample needs an integer field_index.")
        if field_index in samples_by_index:
            raise ValueError(f"Duplicate nominal incidence-angle field_index {field_index}.")
        samples_by_index[field_index] = raw_sample

    values = []
    local_x_values = []
    local_y_values = []
    for field in fields:
        try:
            sample = samples_by_index[field.field_index]
        except KeyError as error:
            raise ValueError(
                f"Nominal incidence-angle data is missing field {field.field_index}."
            ) from error
        if sample.get("source_label") != field.source_label:
            raise ValueError(
                f"Nominal incidence-angle source label for field {field.field_index} "
                f"must be {field.source_label!r}."
            )
        values.append(sample.get("incidence_angle_deg"))
        local_x_values.append(sample.get("incidence_local_x_deg"))
        local_y_values.append(sample.get("incidence_local_y_deg"))
    if set(samples_by_index) != {field.field_index for field in fields}:
        raise ValueError("Nominal incidence-angle data contains unexpected field indices.")

    has_local_x = any(value is not None for value in local_x_values)
    has_local_y = any(value is not None for value in local_y_values)
    if has_local_x != has_local_y or (
        has_local_x
        and (
            any(value is None for value in local_x_values)
            or any(value is None for value in local_y_values)
        )
    ):
        raise ValueError(
            "Nominal incidence-angle data must provide both local components for every field."
        )
    raw_local_axes = payload.get("eyebox_local_axes_world")
    if has_local_x and not isinstance(raw_local_axes, dict):
        raise ValueError(
            "Nominal incidence-angle data with local components needs detector local axes."
        )

    return NominalIncidenceAngleReference(
        values_deg=tuple(values),
        normal_world=tuple(payload.get("eyebox_normal_world", ())),
        provenance=payload.get("provenance", {}),
        local_x_deg=tuple(local_x_values) if has_local_x else None,
        local_y_deg=tuple(local_y_values) if has_local_y else None,
        local_x_world=(
            tuple(raw_local_axes.get("x", ())) if has_local_x else None
        ),
        local_y_world=(
            tuple(raw_local_axes.get("y", ())) if has_local_y else None
        ),
    )


def _validated_local_axes(
    local_x_world: tuple[float, float, float] | None,
    local_y_world: tuple[float, float, float] | None,
) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    """Normalize and validate the two tangent axes used by signed angles."""
    local_x = np.asarray(local_x_world, dtype=np.float64)
    local_y = np.asarray(local_y_world, dtype=np.float64)
    if (
        local_x.shape != (3,)
        or local_y.shape != (3,)
        or not np.all(np.isfinite(local_x))
        or not np.all(np.isfinite(local_y))
    ):
        raise ValueError("Detector local x/y axes must each contain three finite values.")
    x_length = float(np.linalg.norm(local_x))
    y_length = float(np.linalg.norm(local_y))
    if x_length <= 0.0 or y_length <= 0.0:
        raise ValueError("Detector local x/y axes must be non-zero.")
    local_x /= x_length
    local_y /= y_length
    if abs(float(np.dot(local_x, local_y))) > 1.0e-8:
        raise ValueError("Detector local x/y axes must be perpendicular.")
    return (
        tuple(float(value) for value in local_x),
        tuple(float(value) for value in local_y),
    )


@dataclass(frozen=True)
class AngleHitSummary:
    """Peak, total, and support statistics for one sampled angle."""

    field: AngularField
    source_sweep_power: float | None
    total_flux: float
    peak_relative_intensity_percent: float
    illuminated_pixel_count: int
    detector_pixel_count: int
    maximum_pixel_flux: float
    maximum_spatial_intensity: float

    @property
    def illuminated_pixel_percent(self) -> float:
        """Return the fraction of detector pixels with positive stored flux."""
        return 100.0 * self.illuminated_pixel_count / self.detector_pixel_count

    @property
    def mean_positive_pixel_flux(self) -> float:
        """Return mean flux over positive pixels, or zero when there are none."""
        if self.illuminated_pixel_count == 0:
            return 0.0
        return self.total_flux / self.illuminated_pixel_count

    def as_dict(self) -> dict[str, Any]:
        """Return the complete JSON/CSV representation of this angle sample."""
        return {
            **self.field.as_dict(),
            "source_sweep_power": self.source_sweep_power,
            "total_flux": self.total_flux,
            "peak_relative_intensity_percent": self.peak_relative_intensity_percent,
            "illuminated_pixel_count": self.illuminated_pixel_count,
            "detector_pixel_count": self.detector_pixel_count,
            "illuminated_pixel_percent": self.illuminated_pixel_percent,
            "maximum_pixel_flux": self.maximum_pixel_flux,
            "maximum_spatial_intensity": self.maximum_spatial_intensity,
            "mean_positive_pixel_flux": self.mean_positive_pixel_flux,
        }


class EyeboxHitAngleAnalysis:
    """Validated spatial response for all sampled projector angles."""

    def __init__(
        self,
        *,
        response: PixelAngularResponse,
        source_sweep_powers: tuple[float | None, ...],
        incidence_reference: NominalIncidenceAngleReference | None = None,
    ) -> None:
        if len(source_sweep_powers) != response.shape[0]:
            raise ValueError("Source sweep power count must match the field axis.")
        if incidence_reference is not None and len(incidence_reference.values_deg) != response.shape[0]:
            raise ValueError("Nominal incidence-angle count must match the field axis.")
        self.response = response
        self.source_sweep_powers = source_sweep_powers
        self.incidence_reference = incidence_reference
        self.spatial_window_pixels = _spatial_window_size(
            response.shape[1], response.shape[2], SPATIAL_WINDOW_FRACTION
        )
        self.spatial_intensity = _local_mean_cube(
            response.flux, self.spatial_window_pixels
        )

        totals = np.sum(response.flux, axis=(1, 2), dtype=np.float64)
        maximum_spatial_intensity = float(np.max(self.spatial_intensity))
        detector_pixel_count = response.shape[1] * response.shape[2]
        summaries = []
        for field in response.fields:
            field_flux = response.flux[field.field_index]
            total_flux = float(totals[field.field_index])
            peak_flux = float(np.max(field_flux))
            spatial_peak = float(np.max(self.spatial_intensity[field.field_index]))
            relative_percent = (
                100.0 * spatial_peak / maximum_spatial_intensity
                if maximum_spatial_intensity > 0.0
                else 0.0
            )
            summaries.append(
                AngleHitSummary(
                    field=field,
                    source_sweep_power=source_sweep_powers[field.field_index],
                    total_flux=total_flux,
                    peak_relative_intensity_percent=relative_percent,
                    illuminated_pixel_count=int(np.count_nonzero(field_flux > 0.0)),
                    detector_pixel_count=detector_pixel_count,
                    maximum_pixel_flux=peak_flux,
                    maximum_spatial_intensity=spatial_peak,
                )
            )
        self.samples = tuple(summaries)

    @classmethod
    def from_position_space(
        cls,
        data: PositionSpaceData,
        *,
        incidence_reference: NominalIncidenceAngleReference | None = None,
    ) -> EyeboxHitAngleAnalysis:
        """Build the aggregate analysis from one local position-space export."""
        response = PixelAngularResponse.from_position_space(data)
        return cls(
            response=response,
            source_sweep_powers=_source_sweep_powers(data.metadata, response.fields),
            incidence_reference=incidence_reference,
        )

    @property
    def maximum_total_flux(self) -> float:
        """Return the strongest total detector response among sampled angles."""
        return max((sample.total_flux for sample in self.samples), default=0.0)

    @property
    def maximum_spatial_intensity(self) -> float:
        """Return the strongest locally averaged intensity in the cube."""
        return float(np.max(self.spatial_intensity))

    def qualifying_samples(
        self, minimum_relative_intensity_percent: float
    ) -> tuple[AngleHitSummary, ...]:
        """Return positive-response samples at or above one relative threshold."""
        threshold = _threshold_percent(minimum_relative_intensity_percent)
        return tuple(
            sample
            for sample in self.samples
            if sample.total_flux > 0.0
            and sample.peak_relative_intensity_percent + 1.0e-12 >= threshold
        )

    def report_payload(self, *, include_flux: bool = False) -> dict[str, Any]:
        """Return JSON-safe report data, optionally embedding the exact flux cube."""
        default_samples = self.qualifying_samples(DEFAULT_THRESHOLD_PERCENT)
        x_edges = _pixel_edges(self.response.pixel_x_center_mm)
        y_edges = _pixel_edges(self.response.pixel_y_center_mm)
        maximum_hit = self._maximum_hit_record()
        payload = {
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "title": f"{REPORT_TITLE} — {self.response.detector_label} detector",
            "detector": {
                "label": self.response.detector_label,
                "pixels_x": self.response.shape[2],
                "pixels_y": self.response.shape[1],
                "pixel_count": self.response.shape[1] * self.response.shape[2],
                "x_bounds_mm": [float(x_edges[0]), float(x_edges[-1])],
                "y_bounds_mm": [float(y_edges[0]), float(y_edges[-1])],
            },
            "angle_definition": {
                "name": "sampled_nominal_projector_fov",
                "components": ["fov_x_deg", "fov_y_deg"],
                "unit": "degree",
                "interpolation_used": False,
                "individual_ray_incidence_angles_available": False,
                "description": (
                    "Angles are the independently traced nominal projector FOV samples. "
                    "The exported detector cube does not contain each ray's arrival direction."
                ),
            },
            "incidence_angle": self._incidence_angle_payload(),
            "quantity": {
                "name": "local_mean_eyebox_detector_flux_by_sampled_angle_and_position",
                "unit": self.response.flux_unit,
                "relative_reference": (
                    "maximum local mean across all sampled angles and eyebox positions"
                ),
                "threshold_comparison": (
                    "positive local mean and local mean / global maximum >= threshold"
                ),
                "spatial_estimator": "clipped square-neighborhood arithmetic mean",
                "spatial_window_pixels": self.spatial_window_pixels,
                "spatial_window_fraction_of_short_detector_axis": SPATIAL_WINDOW_FRACTION,
            },
            "threshold": {
                "default_percent": DEFAULT_THRESHOLD_PERCENT,
                "step_percent": THRESHOLD_STEP_PERCENT,
                "minimum_percent": 0,
                "maximum_percent": 100,
            },
            "summary": {
                "sample_count": len(self.samples),
                "angles_with_positive_flux": sum(
                    sample.total_flux > 0.0 for sample in self.samples
                ),
                "maximum_spatial_intensity": self.maximum_spatial_intensity,
                "maximum_raw_pixel_flux": float(np.max(self.response.flux)),
                "maximum_intensity_position": maximum_hit,
                "positive_hit_count": sum(sample.illuminated_pixel_count for sample in self.samples),
                "default_qualifying_angle_count": len(default_samples),
                "default_qualifying_field_indices": [
                    sample.field.field_index for sample in default_samples
                ],
            },
            "pixel_x_center_mm": self.response.pixel_x_center_mm.tolist(),
            "pixel_y_center_mm": self.response.pixel_y_center_mm.tolist(),
            "pixel_x_edges_mm": x_edges.tolist(),
            "pixel_y_edges_mm": y_edges.tolist(),
            "samples": [sample.as_dict() for sample in self.samples],
            "intensity": {
                "shape": list(self.response.shape),
                "axes": ["field", "pixel_y", "pixel_x"],
                "dtype": "float64",
                "byte_order": "little",
                "encoding": "base64" if include_flux else "derived_from_source_position_space_npz",
            },
            "source_flux": {
                "shape": list(self.response.shape),
                "axes": ["field", "pixel_y", "pixel_x"],
                "encoding": "source_position_space_npz",
            },
        }
        if include_flux:
            little_endian = np.asarray(self.spatial_intensity, dtype="<f8", order="C")
            payload["intensity"]["data_base64"] = base64.b64encode(
                little_endian.tobytes(order="C")
            ).decode("ascii")
        return payload

    def _incidence_angle_payload(self) -> dict[str, Any]:
        if self.incidence_reference is not None:
            return self.incidence_reference.as_dict()
        return {
            "available": False,
            "name": "incidence_angle_to_eyebox_normal",
            "unit": "degree",
            "individual_ray_incidence_angles_available": False,
            "reason": (
                "The copied position-space and native detector files contain flux, "
                "but no incoming-ray directions."
            ),
        }

    def _maximum_hit_record(self) -> dict[str, Any] | None:
        if self.maximum_spatial_intensity <= 0.0:
            return None
        field_index, y_index, x_index = (
            int(index)
            for index in np.unravel_index(
                np.argmax(self.spatial_intensity), self.response.shape
            )
        )
        field = self.response.fields[field_index]
        return {
            "field_index": field_index,
            "source_label": field.source_label,
            "fov_x_deg": field.fov_x_deg,
            "fov_y_deg": field.fov_y_deg,
            "pixel_x_index": x_index,
            "pixel_y_index": y_index,
            "pixel_x_mm": float(self.response.pixel_x_center_mm[x_index]),
            "pixel_y_mm": float(self.response.pixel_y_center_mm[y_index]),
            "intensity": self.maximum_spatial_intensity,
        }


def write_eyebox_hit_angle_report(
    analysis: EyeboxHitAngleAnalysis,
    output_directory: str | Path,
    *,
    source_npz_path: str | Path | None = None,
    source_metadata_path: str | Path | None = None,
    source_incidence_path: str | Path | None = None,
) -> dict[str, Path]:
    """Write the offline HTML page, exact JSON, and all-angle CSV table."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    html_path = output_directory / "index.html"
    json_path = output_directory / "report.json"
    csv_path = output_directory / "angle_hits.csv"

    files = {
        "html": html_path.name,
        "json": json_path.name,
        "csv": csv_path.name,
        "source_npz": _relative_file_link(source_npz_path, output_directory),
        "source_metadata": _relative_file_link(source_metadata_path, output_directory),
        "source_incidence_angles": _relative_file_link(
            source_incidence_path, output_directory
        ),
        "source_detector_html": _relative_file_link(
            None
            if source_npz_path is None
            else Path(source_npz_path).with_name("position_space.html"),
            output_directory,
        ),
    }
    payload = analysis.report_payload(include_flux=False)
    payload["files"] = files
    json_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_angle_csv(csv_path, analysis.samples)

    browser_payload = analysis.report_payload(include_flux=True)
    browser_payload["files"] = files
    serialized = json_for_script(browser_payload)
    html_path.write_text(
        with_report_interactions(
            HTML_TEMPLATE.replace("__REPORT_LAYOUT_VERSION__", REPORT_LAYOUT_VERSION).replace(
                "__EYEBOX_HIT_ANGLE_DATA__", serialized
            )
        ),
        encoding="utf-8",
    )
    return {
        "html": html_path.resolve(),
        "json": json_path.resolve(),
        "csv": csv_path.resolve(),
    }


def _write_angle_csv(path: Path, samples: tuple[AngleHitSummary, ...]) -> None:
    columns = (
        "field_index",
        "source_label",
        "source_object_index",
        "source_sweep_power",
        "fov_x_deg",
        "fov_y_deg",
        "total_flux",
        "peak_relative_intensity_percent",
        "illuminated_pixel_count",
        "detector_pixel_count",
        "illuminated_pixel_percent",
        "maximum_pixel_flux",
        "maximum_spatial_intensity",
        "mean_positive_pixel_flux",
    )
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(sample.as_dict() for sample in samples)


def _source_sweep_powers(
    metadata: Any, fields: tuple[AngularField, ...]
) -> tuple[float | None, ...]:
    raw_fields = metadata.get("fields") if isinstance(metadata, dict) else None
    if not isinstance(raw_fields, list):
        return (None,) * len(fields)
    result: list[float | None] = [None] * len(fields)
    for fallback_index, raw_field in enumerate(raw_fields):
        if not isinstance(raw_field, dict):
            continue
        field_index = raw_field.get("field_index", fallback_index)
        if isinstance(field_index, bool) or not isinstance(field_index, int):
            continue
        if not 0 <= field_index < len(result):
            continue
        value = raw_field.get("source_sweep_power")
        if isinstance(value, bool):
            continue
        try:
            power = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(power):
            result[field_index] = power
    return tuple(result)


def _threshold_percent(value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError("Relative intensity threshold must be between 0 and 100 percent.") from error
    if not math.isfinite(result) or not 0.0 <= result <= 100.0:
        raise ValueError("Relative intensity threshold must be between 0 and 100 percent.")
    return result


def _pixel_edges(centers: np.ndarray) -> np.ndarray:
    """Return cell edges around strictly increasing detector-pixel centres."""
    if len(centers) == 1:
        return np.array([centers[0] - 0.5, centers[0] + 0.5], dtype=np.float64)
    midpoints = (centers[:-1] + centers[1:]) / 2.0
    first = centers[0] - (midpoints[0] - centers[0])
    last = centers[-1] + (centers[-1] - midpoints[-1])
    return np.concatenate(([first], midpoints, [last]))


def _spatial_window_size(pixels_y: int, pixels_x: int, detector_fraction: float) -> int:
    """Return the same odd, resolution-scaled window used by dense eyebox bounds."""
    size = max(1, round(min(pixels_y, pixels_x) * detector_fraction))
    if size % 2 == 0:
        size += 1
    maximum = min(pixels_y, pixels_x)
    if size > maximum:
        size = maximum if maximum % 2 == 1 else maximum - 1
    return max(1, size)


def _local_mean_cube(flux: np.ndarray, window_pixels: int) -> np.ndarray:
    """Return clipped square-neighborhood means using a fieldwise integral image."""
    radius = window_pixels // 2
    padded = np.pad(flux, ((0, 0), (radius, radius), (radius, radius)))
    integral = np.pad(padded, ((0, 0), (1, 0), (1, 0))).cumsum(axis=1).cumsum(axis=2)
    sums = (
        integral[:, window_pixels:, window_pixels:]
        - integral[:, :-window_pixels, window_pixels:]
        - integral[:, window_pixels:, :-window_pixels]
        + integral[:, :-window_pixels, :-window_pixels]
    )
    pixels_y, pixels_x = flux.shape[1:]
    y_counts = np.array(
        [min(pixels_y, y + radius + 1) - max(0, y - radius) for y in range(pixels_y)]
    )
    x_counts = np.array(
        [min(pixels_x, x + radius + 1) - max(0, x - radius) for x in range(pixels_x)]
    )
    means = sums / np.multiply.outer(y_counts, x_counts)
    means.setflags(write=False)
    return means


def _relative_file_link(path: str | Path | None, output_directory: Path) -> str | None:
    if path is None:
        return None
    path = Path(path).resolve()
    try:
        return Path(os.path.relpath(path, output_directory.resolve())).as_posix()
    except ValueError:
        return path.as_uri()


__all__ = [
    "DEFAULT_THRESHOLD_PERCENT",
    "REPORT_NAME",
    "REPORT_TITLE",
    "SPATIAL_WINDOW_FRACTION",
    "THRESHOLD_STEP_PERCENT",
    "AngleHitSummary",
    "EyeboxHitAngleAnalysis",
    "write_eyebox_hit_angle_report",
]
