"""Trace nominal intended-path arrival angles for a local Zemax export.

The copied OpticStudio ``.DDR`` files contain detector values, not incoming
ray directions.  This development helper therefore traces the exact Apollo14
optimizer snapshot named by the export and writes one nominal incidence angle
for each collimated FOV source.  The resulting sidecar is consumed by
``analyze_eyebox_hit_angles.py`` and remains clearly distinguished from future
per-ray ZRD data collected on the Zemax machine.

Example::

    python examples/trace_nominal_eyebox_incidence.py \
        examples/reports/optimize_pupil_perseus/2026-09-22_16-54-11 \
        examples/reports/export_perseus_zemax/2026-10-29_09-14-16/out/eyebox/position_space.npz
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

from apollo14.elements.partial_mirror import PartialMirror
from apollo14.eyebox_hit_angles import (
    INCIDENCE_REFERENCE_SCHEMA,
    INCIDENCE_REFERENCE_SCHEMA_VERSION,
)
from apollo14.eyebox_overlap import load_position_space
from apollo14.trace import prepare_route, trace_rays
from apollo14.units import nm
from examples.export_perseus_zemax import load_optimizer_report
from helios.merit import build_combiner_branch_routes


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Trace one nominal intended-path incidence angle per collimated "
            "projector field for local report development."
        )
    )
    parser.add_argument("optimizer_report_dir", type=Path)
    parser.add_argument("position_space_npz", type=Path)
    parser.add_argument(
        "--metadata",
        type=Path,
        help="Optional position_space.json path; defaults to the sibling file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="Defaults to nominal_incidence_angles.json beside the position-space NPZ.",
    )
    return parser.parse_args()


def _eyebox_frame(
    metadata: dict[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return normalized detector-local x, y, and normal axes in world space."""
    detector = metadata.get("detector")
    axes = detector.get("zemax_local_axes_world") if isinstance(detector, dict) else None
    if not isinstance(axes, dict):
        raise ValueError("Eyebox detector metadata has no Zemax local axes.")
    local_x = np.asarray(axes.get("x"), dtype=np.float64)
    local_y = np.asarray(axes.get("y"), dtype=np.float64)
    if local_x.shape != (3,) or local_y.shape != (3,):
        raise ValueError("Eyebox detector local x/y axes must each contain three values.")
    x_length = float(np.linalg.norm(local_x))
    y_length = float(np.linalg.norm(local_y))
    if (
        not math.isfinite(x_length)
        or not math.isfinite(y_length)
        or x_length <= 0.0
        or y_length <= 0.0
    ):
        raise ValueError("Eyebox detector local axes must be finite and non-zero.")
    local_x /= x_length
    local_y /= y_length
    if abs(float(np.dot(local_x, local_y))) > 1.0e-8:
        raise ValueError("Eyebox detector local x/y axes must be perpendicular.")
    normal = np.cross(local_x, local_y)
    length = float(np.linalg.norm(normal))
    if not math.isfinite(length) or length <= 0.0:
        raise ValueError("Eyebox detector local axes do not define a normal.")
    return local_x, local_y, normal / length


def _ordered_fields(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    raw_fields = metadata.get("fields")
    if not isinstance(raw_fields, list) or not raw_fields:
        raise ValueError("Position-space metadata has no sampled fields.")
    if any(not isinstance(field, dict) for field in raw_fields):
        raise ValueError("Every position-space field must be an object.")
    fields = sorted(raw_fields, key=lambda field: field.get("field_index", -1))
    for expected_index, field in enumerate(fields):
        if not isinstance(field, dict) or field.get("field_index") != expected_index:
            raise ValueError("Position-space fields must have contiguous zero-based indices.")
        direction = np.asarray(field.get("intended_direction"), dtype=np.float64)
        if direction.shape != (3,) or not np.all(np.isfinite(direction)):
            raise ValueError(f"Field {expected_index} has no finite intended direction.")
    return fields


def _spectrum(npz_path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(npz_path, allow_pickle=False) as data:
        wavelengths_um = np.asarray(data["system_wavelength_um"], dtype=np.float64)
        weights = np.asarray(data["system_wavelength_weight"], dtype=np.float64)
    if wavelengths_um.ndim != 1 or not len(wavelengths_um):
        raise ValueError("Position-space wavelengths must be a non-empty vector.")
    if weights.shape != wavelengths_um.shape or np.any(weights < 0.0) or not np.any(weights > 0.0):
        raise ValueError("Position-space wavelength weights are invalid.")
    return wavelengths_um, weights


def trace_nominal_incidence_reference(
    optimizer_report_dir: str | Path,
    position_space_npz: str | Path,
    *,
    metadata_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return a JSON-safe nominal field-angle reference for one local export."""
    optimizer_report_dir = Path(optimizer_report_dir).resolve()
    position_space = load_position_space(position_space_npz, metadata_path)
    fields = _ordered_fields(position_space.metadata)
    local_x, local_y, normal = _eyebox_frame(position_space.metadata)
    wavelengths_um, wavelength_weights = _spectrum(position_space.npz_path)

    snapshot = load_optimizer_report(optimizer_report_dir)
    mirror_count = sum(
        isinstance(element, PartialMirror) for element in snapshot.system.elements
    )
    if mirror_count <= 0:
        raise ValueError("Optimizer snapshot contains no partial mirrors.")
    routes = build_combiner_branch_routes(
        snapshot.system,
        num_mirrors=mirror_count,
        pupil_name="pupil",
        chassis_name="chassis",
        include_aperture=True,
    )
    prepared_by_wavelength = [
        [prepare_route(route, float(wavelength_um) * 1000.0 * nm) for route in routes]
        for wavelength_um in wavelengths_um
    ]

    samples = []
    for field in fields:
        direction = jnp.asarray(field["intended_direction"])
        beam = snapshot.projector.generate_rays(direction=direction)
        weighted_angle_sum = 0.0
        weighted_local_x_sum = 0.0
        weighted_local_y_sum = 0.0
        weight_sum = 0.0
        observed_min = math.inf
        observed_max = -math.inf
        observed_local_x_min = math.inf
        observed_local_x_max = -math.inf
        observed_local_y_min = math.inf
        observed_local_y_max = -math.inf
        valid_ray_count = 0
        for wavelength_index, prepared_routes in enumerate(prepared_by_wavelength):
            wavelength_weight = float(wavelength_weights[wavelength_index])
            for route in prepared_routes:
                result = trace_rays(route, beam)
                valid = np.asarray(result.valids[..., -1], dtype=bool)
                if not np.any(valid):
                    continue
                directions = np.asarray(result.final_dir, dtype=np.float64)[valid]
                intensities = np.asarray(result.final_intensity, dtype=np.float64)[valid]
                direction_lengths = np.linalg.norm(directions, axis=1)
                finite_directions = np.isfinite(direction_lengths) & (direction_lengths > 0.0)
                directions = directions[finite_directions]
                intensities = intensities[finite_directions]
                direction_lengths = direction_lengths[finite_directions]
                if not len(directions):
                    continue
                directions = directions / direction_lengths[:, np.newaxis]
                normal_projection = np.abs(directions @ normal)
                angles = np.degrees(
                    np.arccos(np.clip(normal_projection, 0.0, 1.0))
                )
                local_x_angles = np.degrees(
                    np.arctan2(directions @ local_x, normal_projection)
                )
                local_y_angles = np.degrees(
                    np.arctan2(directions @ local_y, normal_projection)
                )
                weights = np.maximum(intensities, 0.0) * wavelength_weight
                if not np.any(weights > 0.0):
                    weights = np.full_like(angles, wavelength_weight)
                weighted_angle_sum += float(np.dot(angles, weights))
                weighted_local_x_sum += float(np.dot(local_x_angles, weights))
                weighted_local_y_sum += float(np.dot(local_y_angles, weights))
                weight_sum += float(np.sum(weights))
                observed_min = min(observed_min, float(np.min(angles)))
                observed_max = max(observed_max, float(np.max(angles)))
                observed_local_x_min = min(
                    observed_local_x_min, float(np.min(local_x_angles))
                )
                observed_local_x_max = max(
                    observed_local_x_max, float(np.max(local_x_angles))
                )
                observed_local_y_min = min(
                    observed_local_y_min, float(np.min(local_y_angles))
                )
                observed_local_y_max = max(
                    observed_local_y_max, float(np.max(local_y_angles))
                )
                valid_ray_count += len(angles)
        if weight_sum <= 0.0:
            raise RuntimeError(
                f"No intended-path ray reached the eyebox for {field['source_label']!r}."
            )
        samples.append(
            {
                "field_index": field["field_index"],
                "source_label": field["source_label"],
                "fov_angles_deg": field.get("fov_angles_deg"),
                "incidence_angle_deg": weighted_angle_sum / weight_sum,
                "incidence_local_x_deg": weighted_local_x_sum / weight_sum,
                "incidence_local_y_deg": weighted_local_y_sum / weight_sum,
                "observed_min_deg": observed_min,
                "observed_max_deg": observed_max,
                "observed_local_x_min_deg": observed_local_x_min,
                "observed_local_x_max_deg": observed_local_x_max,
                "observed_local_y_min_deg": observed_local_y_min,
                "observed_local_y_max_deg": observed_local_y_max,
                "valid_local_trace_rays": valid_ray_count,
            }
        )

    return {
        "schema": INCIDENCE_REFERENCE_SCHEMA,
        "schema_version": INCIDENCE_REFERENCE_SCHEMA_VERSION,
        "eyebox_normal_world": normal.tolist(),
        "eyebox_local_axes_world": {
            "x": local_x.tolist(),
            "y": local_y.tolist(),
            "normal": normal.tolist(),
        },
        "samples": samples,
        "provenance": {
            "kind": "apollo14_nominal_intended_path_trace",
            "optimizer_report": str(optimizer_report_dir),
            "position_space_npz": str(position_space.npz_path.resolve()),
            "system_wavelengths_um": wavelengths_um.tolist(),
            "system_wavelength_weights": wavelength_weights.tolist(),
            "collimated_sources": True,
            "zemax_per_ray_directions": False,
            "local_angle_coordinate_definition": (
                "atan2(ray propagation direction projected on the detector-local "
                "axis, absolute projection on the detector normal)"
            ),
            "description": (
                "Local Apollo14 trace of the serialized optimizer geometry; "
                "one intended-path arrival angle per collimated field."
            ),
        },
    }


def main() -> None:
    arguments = _arguments()
    payload = trace_nominal_incidence_reference(
        arguments.optimizer_report_dir,
        arguments.position_space_npz,
        metadata_path=arguments.metadata,
    )
    output_path = arguments.output or arguments.position_space_npz.resolve().with_name(
        "nominal_incidence_angles.json"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(f"Wrote nominal eyebox incidence-angle reference: {output_path.resolve()}")


if __name__ == "__main__":
    main()
