"""Portable mirror-stack geometry for the Zemax model report.

The exporter serializes the design constants that define one parallel mirror
stack.  This module validates that snapshot and derives every dimension used
by the HTML drawing.  Keeping the calculation independent of Apollo14, NumPy,
and Matplotlib lets the generated bundle reproduce the drawing on an
OpticStudio workstation with only Python's standard library.
"""

import math
from dataclasses import dataclass

SCHEMA_VERSION = 1
SCHEMA_NAME = "apollo14.mirror_geometry_report"


@dataclass(frozen=True)
class MirrorGeometryReportSpec:
    """Source dimensions for the model report's mirror-stack tab.

    Angles are relative to the main chassis plane.  The mirror-center pitch is
    parallel to that plane and is the vertical datum in the drawing.
    ``mirror_tip_plane_separation_mm`` is the perpendicular separation between
    the two chassis-parallel planes through corresponding mirror tips.
    """

    source: str
    mirror_count: int
    mirror_width_mm: float
    mirror_plane_to_chassis_deg: float
    wafer_thickness_mm: float
    wafer_angle_deg: float
    mirror_center_pitch_mm: float
    mirror_tip_plane_separation_mm: float

    def __post_init__(self):
        _nonempty_text(self.source, "Mirror geometry source")
        _minimum_int(self.mirror_count, 2, "Mirror count")
        for name in (
            "mirror_width_mm",
            "wafer_thickness_mm",
            "mirror_center_pitch_mm",
            "mirror_tip_plane_separation_mm",
        ):
            _positive_float(getattr(self, name), name)
        _open_interval_float(
            self.mirror_plane_to_chassis_deg,
            0.0,
            90.0,
            "Mirror plane angle",
        )
        _open_interval_float(
            self.wafer_angle_deg,
            0.0,
            90.0,
            "Wafer angle",
        )

    @classmethod
    def from_mapping(cls, value):
        """Validate public input or a serialized prescription mapping."""
        if isinstance(value, cls):
            return value
        if not isinstance(value, dict):
            raise TypeError("Mirror geometry report specification must be a mapping.")

        schema = value.get("schema")
        if schema is not None and schema != SCHEMA_NAME:
            raise ValueError(
                f"Mirror geometry report schema must be {SCHEMA_NAME!r}."
            )
        version = value.get("schema_version")
        if version is not None and (
            isinstance(version, bool) or version != SCHEMA_VERSION
        ):
            raise ValueError(
                f"Mirror geometry report schema_version must be {SCHEMA_VERSION}."
            )

        field_names = {
            "source",
            "mirror_count",
            "mirror_width_mm",
            "mirror_plane_to_chassis_deg",
            "wafer_thickness_mm",
            "wafer_angle_deg",
            "mirror_center_pitch_mm",
            "mirror_tip_plane_separation_mm",
        }
        unknown = sorted(set(value) - field_names - {"schema", "schema_version"})
        if unknown:
            raise ValueError(
                "Unknown mirror geometry report field(s): {}.".format(
                    ", ".join(unknown)
                )
            )
        try:
            return cls(**{name: value[name] for name in field_names})
        except KeyError as error:
            raise ValueError(
                f"Mirror geometry report is missing required field {error.args[0]!r}."
            ) from error
        except TypeError as error:
            raise ValueError(
                f"Invalid mirror geometry report specification: {error}"
            ) from error

    def as_dict(self):
        """Return the validated, JSON-safe prescription representation."""
        return {
            "schema": SCHEMA_NAME,
            "schema_version": SCHEMA_VERSION,
            "source": self.source,
            "mirror_count": int(self.mirror_count),
            "mirror_width_mm": float(self.mirror_width_mm),
            "mirror_plane_to_chassis_deg": float(
                self.mirror_plane_to_chassis_deg
            ),
            "wafer_thickness_mm": float(self.wafer_thickness_mm),
            "wafer_angle_deg": float(self.wafer_angle_deg),
            "mirror_center_pitch_mm": float(self.mirror_center_pitch_mm),
            "mirror_tip_plane_separation_mm": float(
                self.mirror_tip_plane_separation_mm
            ),
        }


def normalize_mirror_geometry_report(specification):
    """Return a validated JSON-safe report request, or ``None``."""
    if specification is None:
        return None
    return MirrorGeometryReportSpec.from_mapping(specification).as_dict()


def calculate_mirror_geometry(specification):
    """Derive all drawing points and dimensions from one source snapshot."""
    normalized = normalize_mirror_geometry_report(specification)
    if normalized is None:
        return None

    mirror_count = normalized["mirror_count"]
    plane_angle_deg = normalized["mirror_plane_to_chassis_deg"]
    wafer_angle_deg = normalized["wafer_angle_deg"]
    wafer_thickness = normalized["wafer_thickness_mm"]
    pitch = normalized["mirror_center_pitch_mm"]
    tip_plane_separation = normalized["mirror_tip_plane_separation_mm"]

    plane_angle_rad = math.radians(plane_angle_deg)
    wafer_angle_rad = math.radians(wafer_angle_deg)
    mirror_height = tip_plane_separation / math.sin(plane_angle_rad)
    stack_span = (mirror_count - 1) * pitch

    # Drawing coordinates are (u, v): +v follows the chassis-parallel center
    # pitch datum and +u is perpendicular to it. Mirror indices increase in
    # the -v direction. This frame removes all projector/world rigid rotation.
    mirror_up = (-math.sin(plane_angle_rad), math.cos(plane_angle_rad))
    centers = []
    top_tips = []
    low_tips = []
    for index in range(mirror_count):
        center = (0.0, stack_span / 2.0 - index * pitch)
        centers.append(list(center))
        top_tips.append(
            [
                center[0] + mirror_height * mirror_up[0] / 2.0,
                center[1] + mirror_height * mirror_up[1] / 2.0,
            ]
        )
        low_tips.append(
            [
                center[0] - mirror_height * mirror_up[0] / 2.0,
                center[1] - mirror_height * mirror_up[1] / 2.0,
            ]
        )

    opposing_delta_u = top_tips[1][0] - low_tips[0][0]
    opposing_delta_v = top_tips[1][1] - low_tips[0][1]
    opposing_distance = math.hypot(opposing_delta_u, opposing_delta_v)
    opposing_to_chassis_deg = math.degrees(
        math.acos(min(1.0, abs(opposing_delta_v) / opposing_distance))
    )
    mirror_normal_spacing = pitch * math.sin(plane_angle_rad)
    pitch_from_wafer = wafer_thickness / math.sin(wafer_angle_rad)

    result = dict(normalized)
    result.update(
        {
            "coordinate_frame": {
                "horizontal_axis": "u, normal to mirror-center pitch datum",
                "vertical_axis": "v, along mirror-center pitch datum",
                "chassis_plane": "parallel to v in this cross-section",
                "length_unit": "mm",
                "angle_unit": "deg",
            },
            "mirror_normal_to_chassis_deg": 90.0 - plane_angle_deg,
            "mirror_height_mm": mirror_height,
            "stack_center_span_mm": stack_span,
            "mirror_normal_spacing_mm": mirror_normal_spacing,
            "same_tip_distance_mm": pitch,
            "opposing_tip_delta_u_mm": opposing_delta_u,
            "opposing_tip_delta_v_mm": opposing_delta_v,
            "opposing_tip_distance_mm": opposing_distance,
            "opposing_tip_to_chassis_deg": opposing_to_chassis_deg,
            "pitch_from_wafer_mm": pitch_from_wafer,
            "pitch_minus_wafer_projection_mm": pitch - pitch_from_wafer,
            "drawing": {
                "centers_uv_mm": centers,
                "top_tips_uv_mm": top_tips,
                "low_tips_uv_mm": low_tips,
                "mirror_up_uv": list(mirror_up),
                "mirror_normal_uv": [
                    math.cos(plane_angle_rad),
                    math.sin(plane_angle_rad),
                ],
            },
        }
    )
    return result


def _finite_float(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number.")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a finite number.") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number.")
    return result


def _positive_float(value, label):
    result = _finite_float(value, label)
    if result <= 0.0:
        raise ValueError(f"{label} must be positive.")
    return result


def _open_interval_float(value, lower, upper, label):
    result = _finite_float(value, label)
    if not lower < result < upper:
        raise ValueError(
            f"{label} must be between {lower} and {upper} degrees."
        )
    return result


def _minimum_int(value, minimum, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be an integer of at least {minimum}.")
    try:
        result = int(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"{label} must be an integer of at least {minimum}."
        ) from error
    if result != value or result < minimum:
        raise ValueError(f"{label} must be an integer of at least {minimum}.")
    return result


def _nonempty_text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be non-empty text.")
    return value
