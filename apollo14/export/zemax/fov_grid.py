"""Numerically clean FOV sampling for exported optical models.

Apollo14's differentiable tracer uses JAX arrays, normally at float32.  That is
appropriate for optimization but can turn an intended 6 degree export sample
into 6.000013 degrees.  An external prescription should make its sampling grid
explicit and stable, so this module builds the export grid in NumPy float64
from decimal-rounded angles and derives the actual direction and beam frame
from those same angles.
"""

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ExportFovSample:
    """One clean FOV coordinate and the beam frame derived from it."""

    angle_x_deg: float
    angle_y_deg: float
    direction: np.ndarray
    beam_local_x: np.ndarray
    beam_local_y: np.ndarray


def build_export_fov_samples(
    base_direction, x_fov_rad, y_fov_rad, num_x=None, num_y=None, *, step_deg=None, decimals=3
):
    """Return a row-major float64 FOV grid built from rounded degree values.

    The rotation order and reference-axis convention match
    :class:`apollo14.projector.FovGrid`.  Unlike that optimization grid, the
    angle axes are rounded *before* rotation, so metadata and traced source
    directions represent the same clean coordinates.

    With ``step_deg``, each axis includes zero and extends outward to cover its
    requested FOV. Otherwise ``num_x``/``num_y`` retain the count-based grid with
    samples at the requested field edges. Specify only one sampling policy.
    """
    decimals = _nonnegative_int(decimals, "decimals")
    base_direction = _unit(base_direction, "base_direction")

    if step_deg is None:
        x_axis_deg = rounded_fov_axis_deg(x_fov_rad, num_x, decimals=decimals)
        y_axis_deg = rounded_fov_axis_deg(y_fov_rad, num_y, decimals=decimals)
    else:
        if num_x is not None or num_y is not None:
            raise ValueError("Specify either step_deg or axis counts, not both.")
        x_axis_deg = stepped_fov_axis_deg(x_fov_rad, step_deg, decimals=decimals)
        y_axis_deg = stepped_fov_axis_deg(y_fov_rad, step_deg, decimals=decimals)
    reference_axis = _reference_axis(base_direction)
    rotation_axis_x = _unit(np.cross(base_direction, reference_axis), "FOV rotation axis x")
    rotation_axis_y = _unit(np.cross(rotation_axis_x, base_direction), "FOV rotation axis y")

    samples = []
    for angle_y_deg in y_axis_deg:
        for angle_x_deg in x_axis_deg:
            direction = _rotate_about_axis(
                base_direction,
                rotation_axis_y,
                math.radians(angle_y_deg),
            )
            direction = _rotate_about_axis(
                direction,
                rotation_axis_x,
                math.radians(angle_x_deg),
            )
            direction = _unit(direction, "exported FOV direction")
            beam_local_x, beam_local_y = _beam_basis(direction)
            samples.append(
                ExportFovSample(
                    angle_x_deg=angle_x_deg,
                    angle_y_deg=angle_y_deg,
                    direction=direction,
                    beam_local_x=beam_local_x,
                    beam_local_y=beam_local_y,
                )
            )
    return samples


def rounded_fov_axis_deg(full_fov_rad, count, *, decimals=3):
    """Return a symmetric FOV axis whose decimal values drive the trace.

    Both field edges are included. An even count therefore has no zero sample;
    inserting one would change the requested step or lose an endpoint.
    """
    count = _positive_int(count, "FOV axis count")
    decimals = _nonnegative_int(decimals, "decimals")
    full_fov_deg = _rounded_full_fov_deg(full_fov_rad, decimals)
    if count == 1:
        return [0.0]

    raw_axis = np.linspace(-full_fov_deg / 2.0, full_fov_deg / 2.0, count)
    axis = [_clean_decimal(value, decimals) for value in raw_axis]
    if len(set(axis)) != count:
        raise ValueError(
            f"FOV axis samples collapse together at {decimals} decimal places; "
            "increase decimals or reduce the sample count."
        )
    return axis


def fov_axis_sample_count(full_fov_rad, step_deg, *, decimals=3):
    """Return the odd sample count of the zero-centered, step-based axis."""
    return len(stepped_fov_axis_deg(full_fov_rad, step_deg, decimals=decimals))


def stepped_fov_axis_deg(full_fov_rad, step_deg, *, decimals=3):
    """Return [-k*step, ..., 0, ..., k*step], covering the rounded full FOV.

    Choose the smallest k whose endpoints reach or exceed both requested field
    edges. For example, a 10-degree full FOV with a 2-degree step spans -6 to +6.
    An already aligned edge stays on that edge; a zero-width FOV samples only zero.
    Counts, coordinates, labels and traced directions all use this same axis.
    """
    decimals = _nonnegative_int(decimals, "decimals")
    full_fov_deg = _rounded_full_fov_deg(full_fov_rad, decimals)
    try:
        step = float(step_deg)
    except (TypeError, ValueError) as error:
        raise ValueError("FOV sample step must be a finite positive angle in degrees.") from error
    if isinstance(step_deg, bool) or not math.isfinite(step) or step <= 0.0:
        raise ValueError("FOV sample step must be a finite positive angle in degrees.")

    rounded_step = _clean_decimal(step, decimals)
    if rounded_step <= 0.0 or not math.isclose(step, rounded_step, rel_tol=1e-12, abs_tol=0.0):
        raise ValueError(
            f"FOV sample step {step:g}° cannot be represented at {decimals} decimal places; "
            "increase decimals or choose a coarser step."
        )

    # Integer decimal units avoid floating-point ceil errors at aligned edges
    # (e.g. 0.7 / 0.1), and constructing multiples avoids accumulated step drift.
    scale = 10 ** decimals
    span_units = round(full_fov_deg * scale)
    step_units = round(rounded_step * scale)
    twice_step = 2 * step_units
    half_count = (span_units + twice_step - 1) // twice_step
    return [index * step_units / scale for index in range(-half_count, half_count + 1)]


def _rounded_full_fov_deg(full_fov_rad, decimals):
    """Use one validation and rounding rule for counts and coordinate arrays."""
    try:
        full_fov_rad = float(full_fov_rad)
    except (TypeError, ValueError) as error:
        raise ValueError("Full FOV must be a finite non-negative angle.") from error
    if not math.isfinite(full_fov_rad) or full_fov_rad < 0.0:
        raise ValueError("Full FOV must be a finite non-negative angle.")
    return _clean_decimal(math.degrees(full_fov_rad), decimals)


def _beam_basis(direction):
    """Match ``Projector._compute_basis`` using float64 arithmetic."""
    direction = _unit(direction, "beam direction")
    reference_axis = _reference_axis(direction)
    local_x = _unit(np.cross(direction, reference_axis), "beam local x")
    local_y = _unit(np.cross(local_x, direction), "beam local y")
    return local_x, local_y


def _reference_axis(direction):
    """Choose the same non-parallel reference axis as ``Projector``."""
    if abs(direction[2]) < 0.9:
        return np.array([0.0, 0.0, 1.0], dtype=np.float64)
    return np.array([1.0, 0.0, 0.0], dtype=np.float64)


def _rotate_about_axis(vector, axis, angle_rad):
    """Rodrigues rotation in float64."""
    cosine = math.cos(angle_rad)
    sine = math.sin(angle_rad)
    return (
        vector * cosine
        + np.cross(axis, vector) * sine
        + axis * np.dot(axis, vector) * (1.0 - cosine)
    )


def _unit(value, name):
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (3,) or not np.all(np.isfinite(result)):
        raise ValueError(f"{name} must be a finite three-component vector.")
    norm = float(np.linalg.norm(result))
    if norm == 0.0:
        raise ValueError(f"{name} must be non-zero.")
    return result / norm


def _clean_decimal(value, decimals):
    rounded = round(float(value), decimals)
    return 0.0 if rounded == 0.0 else rounded


def _positive_int(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer.")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a positive integer.") from error
    if result <= 0 or result != value:
        raise ValueError(f"{name} must be a positive integer.")
    return result


def _nonnegative_int(value, name):
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative integer.")
    try:
        result = int(value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(f"{name} must be a non-negative integer.") from error
    if result < 0 or result != value:
        raise ValueError(f"{name} must be a non-negative integer.")
    return result
