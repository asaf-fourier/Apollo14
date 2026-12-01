"""Local exact angular-response view of a position-space detector cube.

This module owns numeric validation and report serialization.  The browser
presentation lives in ``_pixel_angular_response_template``.  It intentionally
uses the existing sampled Zemax flux cube without interpolation: selecting one
detector pixel returns the measured flux for every nominal projector FOV pair.
"""

from __future__ import annotations

import base64
import json
import math
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from apollo14._pixel_angular_response_template import HTML_TEMPLATE
from apollo14.export.zemax.reporting.html_plotting import REPORT_LAYOUT_VERSION
from apollo14.eyebox_overlap import PositionSpaceData

SCHEMA = "apollo14.pixel_angular_response"
SCHEMA_VERSION = 1
DEFAULT_REPORT_TITLE = "Sampled projector angles by detector pixel"


@dataclass(frozen=True)
class AngularField:
    """One independently traced nominal projector direction."""

    field_index: int
    source_label: str
    source_object_index: int | None
    fov_x_deg: float
    fov_y_deg: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "field_index": self.field_index,
            "source_label": self.source_label,
            "source_object_index": self.source_object_index,
            "fov_x_deg": self.fov_x_deg,
            "fov_y_deg": self.fov_y_deg,
        }


@dataclass(frozen=True)
class PixelAngleFlux:
    """Exact flux at one detector pixel for one sampled FOV direction."""

    field: AngularField
    flux: float


class PixelAngularResponse:
    """Validated field/y/x flux cube with an explicit rectangular FOV grid."""

    def __init__(
        self,
        *,
        detector_label: str,
        flux: np.ndarray,
        pixel_x_center_mm: np.ndarray,
        pixel_y_center_mm: np.ndarray,
        fields: tuple[AngularField, ...],
        flux_unit: str,
    ) -> None:
        self.detector_label = detector_label
        self.flux = flux
        self.pixel_x_center_mm = pixel_x_center_mm
        self.pixel_y_center_mm = pixel_y_center_mm
        self.fields = fields
        self.flux_unit = flux_unit

        self.fov_x_deg = tuple(sorted({field.fov_x_deg for field in fields}))
        self.fov_y_deg = tuple(sorted({field.fov_y_deg for field in fields}))
        field_by_angles = {(field.fov_x_deg, field.fov_y_deg): field for field in fields}
        if len(field_by_angles) != len(fields):
            raise ValueError("Every sampled FOV pair must be unique.")
        if len(self.fov_x_deg) * len(self.fov_y_deg) != len(fields):
            raise ValueError("Sampled FOV angles must form a complete rectangular grid.")
        try:
            self.field_index_by_fov_y_x = tuple(
                tuple(field_by_angles[x_value, y_value].field_index for x_value in self.fov_x_deg)
                for y_value in self.fov_y_deg
            )
        except KeyError as error:
            raise ValueError("Sampled FOV angles must form a complete rectangular grid.") from error

    @classmethod
    def from_position_space(cls, data: PositionSpaceData) -> PixelAngularResponse:
        """Validate and copy a locally loaded ``position_space.npz`` cube."""
        flux = np.array(data.flux, dtype=np.float64, order="C", copy=True)
        if flux.ndim != 3 or any(size <= 0 for size in flux.shape):
            raise ValueError("Position-space flux must have field/y/x dimensions.")
        if not np.all(np.isfinite(flux)) or np.any(flux < 0.0):
            raise ValueError("Position-space flux must contain finite non-negative values.")

        pixel_x = _validated_pixel_centers(
            data.pixel_x_center_mm,
            flux.shape[2],
            "pixel_x_center_mm",
        )
        pixel_y = _validated_pixel_centers(
            data.pixel_y_center_mm,
            flux.shape[1],
            "pixel_y_center_mm",
        )
        fields = _validated_fields(data.metadata, flux.shape[0])
        detector = data.metadata.get("detector")
        detector_label = detector.get("label") if isinstance(detector, dict) else None
        if not isinstance(detector_label, str) or not detector_label.strip():
            detector_label = "detector"
        quantity = data.metadata.get("quantity")
        flux_unit = quantity.get("unit") if isinstance(quantity, dict) else None
        if not isinstance(flux_unit, str) or not flux_unit:
            flux_unit = "OpticStudio detector-flux units per pixel"

        flux.setflags(write=False)
        pixel_x.setflags(write=False)
        pixel_y.setflags(write=False)
        return cls(
            detector_label=detector_label.strip(),
            flux=flux,
            pixel_x_center_mm=pixel_x,
            pixel_y_center_mm=pixel_y,
            fields=fields,
            flux_unit=flux_unit,
        )

    @property
    def shape(self) -> tuple[int, int, int]:
        """Return ``(field, pixel_y, pixel_x)``."""
        return self.flux.shape

    def response_at(self, y_index: int, x_index: int) -> tuple[PixelAngleFlux, ...]:
        """Return exact sampled-angle flux values for one detector pixel."""
        y_index, x_index = self._validated_pixel_indices(y_index, x_index)
        return tuple(
            PixelAngleFlux(field=field, flux=float(self.flux[field.field_index, y_index, x_index]))
            for field in self.fields
        )

    def initial_pixel_indices(self) -> tuple[int, int]:
        """Choose a strongly illuminated pixel shared by the most fields."""
        coverage = np.count_nonzero(self.flux > 0.0, axis=0)
        minimum = np.min(self.flux, axis=0)
        total = np.sum(self.flux, axis=0)
        center_y = (self.shape[1] - 1) / 2.0
        center_x = (self.shape[2] - 1) / 2.0
        best = max(
            np.ndindex(coverage.shape),
            key=lambda indices: (
                int(coverage[indices]),
                float(minimum[indices]),
                float(total[indices]),
                -((indices[0] - center_y) ** 2 + (indices[1] - center_x) ** 2),
            ),
        )
        return int(best[0]), int(best[1])

    def report_payload(self, *, include_flux: bool) -> dict[str, Any]:
        """Return JSON-safe report data, optionally with the exact binary cube."""
        initial_y, initial_x = self.initial_pixel_indices()
        x_edges = _pixel_edges(self.pixel_x_center_mm)
        y_edges = _pixel_edges(self.pixel_y_center_mm)
        payload: dict[str, Any] = {
            "schema": SCHEMA,
            "schema_version": SCHEMA_VERSION,
            "title": f"{DEFAULT_REPORT_TITLE} — {self.detector_label} detector",
            "detector": {
                "label": self.detector_label,
                "pixels_x": self.shape[2],
                "pixels_y": self.shape[1],
                "x_bounds_mm": [float(x_edges[0]), float(x_edges[-1])],
                "y_bounds_mm": [float(y_edges[0]), float(y_edges[-1])],
            },
            "quantity": {
                "name": "sampled_field_flux_per_detector_pixel",
                "unit": self.flux_unit,
                "illuminated_rule": "flux > 0",
                "interpolation_used": False,
            },
            "pixel_x_center_mm": self.pixel_x_center_mm.tolist(),
            "pixel_y_center_mm": self.pixel_y_center_mm.tolist(),
            "fov": {
                "x_deg": list(self.fov_x_deg),
                "y_deg": list(self.fov_y_deg),
                "field_index_by_y_x": [list(row) for row in self.field_index_by_fov_y_x],
            },
            "fields": [field.as_dict() for field in self.fields],
            "initial_pixel": {
                "x_index": initial_x,
                "y_index": initial_y,
                "x_center_mm": float(self.pixel_x_center_mm[initial_x]),
                "y_center_mm": float(self.pixel_y_center_mm[initial_y]),
            },
            "flux": {
                "shape": list(self.shape),
                "axes": ["field", "pixel_y", "pixel_x"],
                "dtype": "float64",
                "byte_order": "little",
                "encoding": "base64" if include_flux else "source_position_space_npz",
            },
        }
        if include_flux:
            little_endian = np.asarray(self.flux, dtype="<f8", order="C")
            payload["flux"]["data_base64"] = base64.b64encode(
                little_endian.tobytes(order="C")
            ).decode("ascii")
        return payload

    def _validated_pixel_indices(self, y_index: int, x_index: int) -> tuple[int, int]:
        try:
            y_index = int(y_index)
            x_index = int(x_index)
        except (TypeError, ValueError) as error:
            raise IndexError("Pixel indices must be integers.") from error
        if not 0 <= y_index < self.shape[1] or not 0 <= x_index < self.shape[2]:
            raise IndexError(
                f"Pixel (x={x_index}, y={y_index}) is outside "
                f"0..{self.shape[2] - 1}, 0..{self.shape[1] - 1}."
            )
        return y_index, x_index


def write_pixel_angular_response_report(
    response: PixelAngularResponse,
    output_directory: str | Path,
    *,
    source_npz_path: str | Path | None = None,
    source_metadata_path: str | Path | None = None,
) -> dict[str, Path]:
    """Write a self-contained interactive HTML report and compact metadata."""
    output_directory = Path(output_directory)
    output_directory.mkdir(parents=True, exist_ok=True)
    html_path = output_directory / "index.html"
    json_path = output_directory / "report.json"

    files = {
        "html": html_path.name,
        "json": json_path.name,
        "source_npz": _relative_file_link(source_npz_path, output_directory),
        "source_metadata": _relative_file_link(source_metadata_path, output_directory),
        "source_detector_html": _relative_file_link(
            None if source_npz_path is None else Path(source_npz_path).with_name("position_space.html"),
            output_directory,
        ),
    }
    metadata = response.report_payload(include_flux=False)
    metadata["files"] = files
    json_path.write_text(
        json.dumps(metadata, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    browser_payload = response.report_payload(include_flux=True)
    browser_payload["files"] = files
    serialized = json.dumps(browser_payload, separators=(",", ":"), allow_nan=False).replace(
        "</", "<\\/"
    )
    html_path.write_text(
        HTML_TEMPLATE.replace("__REPORT_LAYOUT_VERSION__", REPORT_LAYOUT_VERSION).replace(
            "__PIXEL_ANGULAR_RESPONSE_DATA__", serialized
        ),
        encoding="utf-8",
    )
    return {"html": html_path.resolve(), "json": json_path.resolve()}


def _validated_pixel_centers(values: Any, expected_count: int, name: str) -> np.ndarray:
    result = np.array(values, dtype=np.float64, copy=True)
    if result.shape != (expected_count,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must contain one finite value per detector pixel.")
    if expected_count > 1 and np.any(np.diff(result) <= 0.0):
        raise ValueError(f"{name} must be strictly increasing.")
    return result


def _validated_fields(metadata: Any, field_count: int) -> tuple[AngularField, ...]:
    raw_fields = metadata.get("fields") if isinstance(metadata, dict) else None
    if not isinstance(raw_fields, list) or len(raw_fields) != field_count:
        raise ValueError("Position-space metadata must describe every flux field.")
    fields: list[AngularField | None] = [None] * field_count
    for fallback_index, raw_field in enumerate(raw_fields):
        if not isinstance(raw_field, dict):
            raise ValueError("Every position-space field must be a mapping.")
        field_index = raw_field.get("field_index", fallback_index)
        if isinstance(field_index, bool) or not isinstance(field_index, int):
            raise ValueError("Every position-space field_index must be an integer.")
        if not 0 <= field_index < field_count or fields[field_index] is not None:
            raise ValueError("Position-space field indices must uniquely cover the flux field axis.")
        angles = raw_field.get("fov_angles_deg")
        if not isinstance(angles, list | tuple) or len(angles) != 2:
            raise ValueError("Every position-space field needs FOV x/y angles.")
        fov_x = _finite_float(angles[0], "FOV x angle")
        fov_y = _finite_float(angles[1], "FOV y angle")
        source_label = raw_field.get("source_label", f"field_{field_index}")
        if not isinstance(source_label, str) or not source_label:
            source_label = f"field_{field_index}"
        source_object_index = raw_field.get("source_object_index")
        if source_object_index is not None and (
            isinstance(source_object_index, bool) or not isinstance(source_object_index, int)
        ):
            raise ValueError("source_object_index must be an integer or null.")
        fields[field_index] = AngularField(
            field_index=field_index,
            source_label=source_label,
            source_object_index=source_object_index,
            fov_x_deg=fov_x,
            fov_y_deg=fov_y,
        )
    return tuple(field for field in fields if field is not None)


def _finite_float(value: Any, name: str) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must be finite.") from error
    if not math.isfinite(result):
        raise ValueError(f"{name} must be finite.")
    return result


def _pixel_edges(centers: np.ndarray) -> np.ndarray:
    if len(centers) == 1:
        return np.array([centers[0] - 0.5, centers[0] + 0.5])
    edges = np.empty(len(centers) + 1, dtype=np.float64)
    edges[1:-1] = (centers[:-1] + centers[1:]) / 2.0
    edges[0] = centers[0] - (edges[1] - centers[0])
    edges[-1] = centers[-1] + (centers[-1] - edges[-2])
    return edges


def _relative_file_link(path: str | Path | None, output_directory: Path) -> str | None:
    if path is None:
        return None
    path = Path(path)
    if not path.is_file():
        return None
    return Path(os.path.relpath(path.resolve(), output_directory.resolve())).as_posix()


__all__ = [
    "AngularField",
    "PixelAngleFlux",
    "PixelAngularResponse",
    "write_pixel_angular_response_report",
]
