"""Tests for the clean float64 FOV grid used by external exports."""

import math

import jax.numpy as jnp
import numpy as np
import pytest

from apollo14.export.zemax.fov_grid import (
    build_export_fov_samples,
    fov_axis_sample_count,
    rounded_fov_axis_deg,
    stepped_fov_axis_deg,
)
from apollo14.projector import FovGrid, Projector


def test_rounded_axis_values_drive_fractional_steps_without_float_residue():
    assert rounded_fov_axis_deg(math.radians(1.000001), 3) == [-0.5, 0.0, 0.5]
    assert rounded_fov_axis_deg(math.radians(0.500001), 3) == [-0.25, 0.0, 0.25]
    assert rounded_fov_axis_deg(math.radians(2.0), 4) == [-1.0, -0.333, 0.333, 1.0]


def test_export_samples_derive_directions_and_frames_from_clean_angles():
    samples = build_export_fov_samples(
        [0.0, -1.0, 0.0],
        math.radians(1.000001),
        math.radians(0.500001),
        3,
        3,
    )

    assert [(sample.angle_x_deg, sample.angle_y_deg) for sample in samples] == [
        (-0.5, -0.25),
        (0.0, -0.25),
        (0.5, -0.25),
        (-0.5, 0.0),
        (0.0, 0.0),
        (0.5, 0.0),
        (-0.5, 0.25),
        (0.0, 0.25),
        (0.5, 0.25),
    ]
    for sample in samples:
        assert sample.direction.dtype == np.float64
        assert np.isclose(np.linalg.norm(sample.direction), 1.0)
        assert np.isclose(np.linalg.norm(sample.beam_local_x), 1.0)
        assert np.isclose(np.linalg.norm(sample.beam_local_y), 1.0)
        assert np.isclose(np.dot(sample.direction, sample.beam_local_x), 0.0)
        assert np.isclose(np.dot(sample.direction, sample.beam_local_y), 0.0)


def test_float64_export_grid_preserves_the_projector_grid_convention():
    base_direction = np.array([0.0, -0.97, 0.23])
    x_fov = math.radians(10.0)
    y_fov = math.radians(12.0)
    exported = build_export_fov_samples(base_direction, x_fov, y_fov, 3, 3)
    traced = FovGrid(jnp.asarray(base_direction), x_fov, y_fov, 3, 3)
    projector = Projector.uniform(
        position=jnp.zeros(3),
        direction=jnp.asarray(base_direction),
        beam_width=1.0,
        beam_height=1.0,
        nx=1,
        ny=1,
    )

    assert np.allclose(
        np.asarray([sample.direction for sample in exported]),
        np.asarray(traced.flat_directions),
        atol=5e-7,
    )
    for sample in exported:
        jax_x, jax_y = projector._compute_basis(jnp.asarray(sample.direction))
        assert np.allclose(sample.beam_local_x, np.asarray(jax_x), atol=2e-7)
        assert np.allclose(sample.beam_local_y, np.asarray(jax_y), atol=2e-7)


@pytest.mark.parametrize("count", [0, -1, 1.5])
def test_export_grid_rejects_invalid_axis_counts(count):
    with pytest.raises(ValueError, match="positive integer"):
        rounded_fov_axis_deg(math.radians(1.0), count)


def test_export_grid_rejects_samples_that_collapse_after_rounding():
    with pytest.raises(ValueError, match="collapse together"):
        rounded_fov_axis_deg(math.radians(0.0001), 3, decimals=3)


@pytest.mark.parametrize(
    ("full_fov_deg", "step_deg", "expected"),
    [
        (10.0, 2.0, 7),
        (12.0, 2.0, 7),
        (10.0, 1.0, 11),
        (1.0, 0.25, 5),
        (0.0, 2.0, 1),
        (10.00001, 2.0, 7),
        (10.0, 3.0, 5),
        (1.0, 3.0, 3),
    ],
)
def test_step_based_counts_include_zero_and_cover_field_edges(full_fov_deg, step_deg, expected):
    assert fov_axis_sample_count(math.radians(full_fov_deg), step_deg) == expected


@pytest.mark.parametrize("step_deg", [0.0, -1.0, float("nan"), float("inf"), True, None])
def test_step_based_counts_reject_invalid_configuration(step_deg):
    with pytest.raises(ValueError, match="finite positive angle"):
        fov_axis_sample_count(math.radians(10.0), step_deg)


@pytest.mark.parametrize(
    ("full_fov_deg", "step_deg", "expected"),
    [
        (10.0, 2.0, [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0]),
        (12.0, 2.0, [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0]),
        (12.000001, 2.0, [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0]),
        (10.0, 3.0, [-6.0, -3.0, 0.0, 3.0, 6.0]),
        (1.0, 2.0, [-2.0, 0.0, 2.0]),
        (0.0, 2.0, [0.0]),
        (0.5, 0.1, [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]),
        (0.6, 0.1, [-0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3]),
    ],
)
def test_stepped_axes_expand_from_zero_without_fractional_step_or_extra_aligned_edge(
    full_fov_deg, step_deg, expected
):
    axis = stepped_fov_axis_deg(math.radians(full_fov_deg), step_deg)
    assert axis == expected
    assert axis.count(0.0) == 1
    assert math.copysign(1.0, axis[len(axis) // 2]) == 1.0
    if len(axis) > 1:
        np.testing.assert_allclose(np.diff(axis), step_deg, rtol=0, atol=1e-15)


@pytest.mark.parametrize("step_deg", [0.0001, 0.1234])
def test_stepped_axes_reject_steps_that_cannot_keep_the_configured_precision(step_deg):
    with pytest.raises(ValueError, match="increase decimals"):
        stepped_fov_axis_deg(math.radians(1.0), step_deg)


def test_stepped_export_samples_include_on_axis_direction_and_use_expanded_angles():
    base_direction = np.array([0.0, -1.0, 0.0])
    samples = build_export_fov_samples(
        base_direction, math.radians(10), math.radians(12), step_deg=2.0
    )
    expected_axis = [-6.0, -4.0, -2.0, 0.0, 2.0, 4.0, 6.0]
    assert [(item.angle_x_deg, item.angle_y_deg) for item in samples] == [
        (x, y) for y in expected_axis for x in expected_axis
    ]
    np.testing.assert_array_equal(samples[24].direction, base_direction)
    # Compare all directions with the established count-based convention on the
    # expanded 12-degree span; changing only metadata would fail this check.
    reference = build_export_fov_samples(
        base_direction, math.radians(12), math.radians(12), 7, 7
    )
    for sample, expected in zip(samples, reference, strict=True):
        np.testing.assert_array_equal(sample.direction, expected.direction)
        np.testing.assert_array_equal(sample.beam_local_x, expected.beam_local_x)
        np.testing.assert_array_equal(sample.beam_local_y, expected.beam_local_y)


def test_export_samples_reject_mixed_count_and_step_policies():
    with pytest.raises(ValueError, match="either step_deg or axis counts"):
        build_export_fov_samples([0, -1, 0], 1.0, 1.0, 3, 3, step_deg=2.0)


@pytest.mark.parametrize("full_fov_rad", [-1.0, float("nan"), float("inf"), None])
def test_counts_and_coordinates_share_fov_validation(full_fov_rad):
    with pytest.raises(ValueError, match="finite non-negative angle"):
        fov_axis_sample_count(full_fov_rad, 2.0)
    with pytest.raises(ValueError, match="finite non-negative angle"):
        rounded_fov_axis_deg(full_fov_rad, 3)
