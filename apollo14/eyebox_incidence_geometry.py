"""Detector-local incidence directions from an exported Perseus prescription.

The local development export contains one collimated source direction per
field and a bank of parallel partial mirrors.  Every intended-path ray reaches
the eyebox after one reflection from one of those parallel planes, so its
arrival direction can be calculated from the serialized prescription without
running Zemax or tracing the optical model again.

This module validates the calculated direction against the independently
stored scalar incidence angle for every field before exposing signed x/y
components to a report.  A wrong mirror selection or coordinate convention
therefore fails rather than producing a plausible but mislabeled plot.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from apollo14.export.zemax.placement import tilts_to_rotation
from apollo14.eyebox_hit_angles import NominalIncidenceAngleReference
from apollo14.pixel_angular_response import AngularField

DEFAULT_SCALAR_VALIDATION_TOLERANCE_DEG = 1.0e-3


def incidence_reference_from_prescription(
    reference: NominalIncidenceAngleReference,
    fields: tuple[AngularField, ...],
    position_metadata: Mapping[str, Any],
    prescription: Mapping[str, Any],
    *,
    prescription_source: str | None = None,
    scalar_tolerance_deg: float = DEFAULT_SCALAR_VALIDATION_TOLERANCE_DEG,
) -> NominalIncidenceAngleReference:
    """Add signed eyebox-local components calculated from exported geometry.

    ``reference`` supplies an independently calculated incidence magnitude for
    validation.  The returned x/y values come from the reflected arrival
    vector itself; source FOV coordinates are never used as incidence angles.
    """
    if reference.has_local_components:
        return reference
    if not isinstance(position_metadata, Mapping):
        raise ValueError("Position-space metadata must be an object.")
    if not isinstance(prescription, Mapping):
        raise ValueError("Exported prescription must be an object.")
    if not math.isfinite(scalar_tolerance_deg) or scalar_tolerance_deg <= 0.0:
        raise ValueError("Scalar incidence validation tolerance must be positive.")
    if tuple(field.field_index for field in fields) != tuple(range(len(fields))):
        raise ValueError("Incidence fields must have contiguous zero-based indices.")

    local_x, local_y, detector_normal = _detector_frame(position_metadata)
    reference_normal = _unit(reference.normal_world, "stored eyebox normal")
    if abs(float(np.dot(reference_normal, detector_normal))) < 1.0 - 1.0e-8:
        raise ValueError(
            "The stored incidence normal does not match the exported detector plane."
        )

    mirror_normal, mirror_names = _common_partial_mirror_normal(prescription)
    metadata_by_index = _field_metadata_by_index(position_metadata, fields)

    local_x_deg: list[float] = []
    local_y_deg: list[float] = []
    scalar_errors: list[float] = []
    for field in fields:
        metadata = metadata_by_index[field.field_index]
        incident = _reflected_direction(
            metadata.get("intended_direction"),
            mirror_normal,
            field.source_label,
        )
        normal_projection = abs(float(np.dot(incident, detector_normal)))
        scalar_deg = math.degrees(
            math.acos(float(np.clip(normal_projection, 0.0, 1.0)))
        )
        local_x_deg.append(
            math.degrees(
                math.atan2(float(np.dot(incident, local_x)), normal_projection)
            )
        )
        local_y_deg.append(
            math.degrees(
                math.atan2(float(np.dot(incident, local_y)), normal_projection)
            )
        )
        scalar_errors.append(
            abs(scalar_deg - reference.values_deg[field.field_index])
        )

    maximum_error = max(scalar_errors, default=0.0)
    if maximum_error > scalar_tolerance_deg:
        raise ValueError(
            "Prescription-derived incident directions disagree with the stored "
            f"scalar incidence angles by up to {maximum_error:.6g}°, exceeding "
            f"the {scalar_tolerance_deg:.6g}° tolerance."
        )

    provenance = dict(reference.provenance)
    component_provenance: dict[str, Any] = {
        "kind": "exported_prescription_incident_direction",
        "calculation": "reflect stored collimated field direction about common partial-mirror plane",
        "reflectors": list(mirror_names),
        "common_mirror_normal_world": mirror_normal.tolist(),
        "maximum_scalar_validation_error_deg": maximum_error,
        "rms_scalar_validation_error_deg": float(
            np.sqrt(np.mean(np.square(scalar_errors)))
        ),
        "scalar_validation_tolerance_deg": scalar_tolerance_deg,
        "zemax_retrace_used": False,
    }
    if prescription_source is not None:
        component_provenance["prescription"] = prescription_source
    provenance["local_incidence_components"] = component_provenance

    return NominalIncidenceAngleReference(
        values_deg=reference.values_deg,
        normal_world=reference.normal_world,
        provenance=provenance,
        local_x_deg=tuple(local_x_deg),
        local_y_deg=tuple(local_y_deg),
        local_x_world=tuple(float(value) for value in local_x),
        local_y_world=tuple(float(value) for value in local_y),
    )


def _detector_frame(
    position_metadata: Mapping[str, Any],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    detector = position_metadata.get("detector")
    axes = detector.get("zemax_local_axes_world") if isinstance(detector, Mapping) else None
    if not isinstance(axes, Mapping):
        raise ValueError("Eyebox metadata has no Zemax detector-local axes.")
    local_x = _unit(axes.get("x"), "eyebox local x axis")
    local_y = _unit(axes.get("y"), "eyebox local y axis")
    if abs(float(np.dot(local_x, local_y))) > 1.0e-8:
        raise ValueError("Eyebox detector-local x/y axes must be perpendicular.")
    normal = _unit(np.cross(local_x, local_y), "eyebox detector normal")
    return local_x, local_y, normal


def _common_partial_mirror_normal(
    prescription: Mapping[str, Any],
) -> tuple[np.ndarray, tuple[str, ...]]:
    objects = prescription.get("objects")
    if not isinstance(objects, Sequence) or isinstance(objects, (str, bytes)):
        raise ValueError("Exported prescription has no object list.")
    mirrors = [
        item
        for item in objects
        if isinstance(item, Mapping)
        and item.get("type") == "rectangular_volume"
        and isinstance(item.get("comment"), str)
        and item["comment"].startswith("mirror_")
    ]
    if not mirrors:
        raise ValueError("Exported prescription has no partial-mirror objects.")

    normals = []
    names = []
    for mirror in mirrors:
        tilt = mirror.get("tilt_deg")
        if (
            not isinstance(tilt, Sequence)
            or isinstance(tilt, (str, bytes))
            or len(tilt) != 3
        ):
            raise ValueError(f"Partial mirror {mirror['comment']!r} has invalid tilts.")
        try:
            rotation = tilts_to_rotation(*(float(value) for value in tilt))
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"Partial mirror {mirror['comment']!r} has invalid tilts."
            ) from error
        normals.append(_unit(rotation[:, 2], f"partial mirror {mirror['comment']} normal"))
        names.append(mirror["comment"])

    common = normals[0]
    for name, normal in zip(names[1:], normals[1:], strict=True):
        aligned = normal if float(np.dot(normal, common)) >= 0.0 else -normal
        if float(np.linalg.norm(aligned - common)) > 1.0e-8:
            raise ValueError(
                "Intended-path partial mirrors are not parallel; one nominal "
                f"incident direction per field is insufficient ({name!r})."
            )
    return common, tuple(names)


def _field_metadata_by_index(
    position_metadata: Mapping[str, Any],
    fields: tuple[AngularField, ...],
) -> dict[int, Mapping[str, Any]]:
    raw_fields = position_metadata.get("fields")
    if not isinstance(raw_fields, Sequence) or isinstance(raw_fields, (str, bytes)):
        raise ValueError("Position-space metadata has no field list.")
    by_index: dict[int, Mapping[str, Any]] = {}
    for item in raw_fields:
        if not isinstance(item, Mapping):
            raise ValueError("Every position-space field must be an object.")
        index = item.get("field_index")
        if isinstance(index, bool) or not isinstance(index, int) or index in by_index:
            raise ValueError("Position-space field indices must be unique integers.")
        by_index[index] = item
    if set(by_index) != set(range(len(fields))):
        raise ValueError("Position-space fields do not match the incidence field grid.")
    for field in fields:
        if by_index[field.field_index].get("source_label") != field.source_label:
            raise ValueError(
                f"Position-space field {field.field_index} has a mismatched source label."
            )
    return by_index


def _reflected_direction(value: Any, normal: np.ndarray, label: str) -> np.ndarray:
    direction = _unit(value, f"stored direction for {label!r}")
    return _unit(
        direction - 2.0 * float(np.dot(direction, normal)) * normal,
        f"incident direction for {label!r}",
    )


def _unit(value: Any, name: str) -> np.ndarray:
    try:
        vector = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{name} must contain three finite values.") from error
    if vector.shape != (3,) or not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain three finite values.")
    length = float(np.linalg.norm(vector))
    if length <= 0.0:
        raise ValueError(f"{name} must be non-zero.")
    return vector / length


__all__ = [
    "DEFAULT_SCALAR_VALIDATION_TOLERANCE_DEG",
    "incidence_reference_from_prescription",
]
