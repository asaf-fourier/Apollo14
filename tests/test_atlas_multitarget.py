"""Compatibility coverage for Apollo14's multi-region Atlas objectives."""

import atlas
import jax.numpy as jnp
import numpy as np
import pytest
from atlas.core.stack import Stack
from atlas.core.tmm import _precompute_fixed_nk_data, compute_rt

from apollo14.atlas_multitarget import (
    MultiTarget,
    OpticalDesigner,
    Target,
    compute_rt_polarized,
)
from apollo14.coating_materials import balzers_nb2o5, schott_n_basf2


def _layers():
    return [
        atlas.Layer(material=schott_n_basf2),
        atlas.Layer(
            material=balzers_nb2o5,
            thickness=60.0,
            vary_thickness=True,
            thickness_bounds=(20.0, 120.0),
            thickness_tolerance=0.2,
        ),
        atlas.Layer(material=atlas.Materials.moveon.SiO2, thickness=90.0),
        atlas.Layer(material=schott_n_basf2),
    ]


def test_target_accepts_explicit_wavelengths_and_scalar_reflectance():
    target = Target(
        wavelength_points=[450.0, 525.0, 650.0],
        angles=(10.0, 20.0),
        num_angles=2,
        reflectance=0.03,
        goal="at_most",
        name="suppression",
    )

    np.testing.assert_allclose(
        target.get_wavelength_array() * 1e9, [450.0, 525.0, 650.0], atol=1e-4
    )
    np.testing.assert_allclose(target.get_target_reflectance(), 0.03)
    assert target.wavelengths == (450.0, 650.0)
    assert target.num_wavelengths == 3


@pytest.mark.parametrize(
    ("options", "message"),
    [
        ({"num_samples": 0}, "num_samples"),
        ({"beta": 1.1}, "beta"),
        ({"alpha": -0.1}, "alpha"),
    ],
)
def test_designer_rejects_invalid_robust_options(options, message):
    target = Target(
        wavelengths=(500.0, 600.0),
        num_wavelengths=2,
        reflectance=0.05,
    )

    with pytest.raises(ValueError, match=message):
        OpticalDesigner(_layers(), target).optimize(
            method="lbfgs", max_iterations=0, robust=True, **options
        )


def test_designer_optimizes_and_reports_every_target_region():
    target = MultiTarget([
        Target(
            wavelengths=(500.0, 600.0),
            num_wavelengths=2,
            angles=(35.0, 36.0),
            num_angles=2,
            reflectance=0.05,
            polarization="s",
            name="display",
        ),
        Target(
            wavelengths=(500.0, 600.0),
            num_wavelengths=2,
            angles=(10.0, 20.0),
            num_angles=2,
            reflectance=0.0,
            polarization="both",
            goal="at_most",
            aggregate="soft_max",
            weight=0.01,
            name="suppression",
        ),
    ])

    result = OpticalDesigner(_layers(), target).optimize(
        method="lbfgs", max_iterations=0, robust=True, num_samples=2
    )

    assert result.reflectance.shape == (2, 2)
    assert [region.name for region in result.regions] == ["display", "suppression"]
    assert all(np.isfinite(region.worst_violation) for region in result.regions)
    assert np.isfinite(result.merit)
    assert np.isfinite(result.nominal_merit)


def test_compute_rt_polarized_matches_individual_atlas_calls():
    stack = Stack(_layers())
    wavelengths = jnp.asarray([500e-9, 600e-9])
    angles = jnp.asarray([0.1, 0.2])
    thicknesses = stack.get_thickness_array()
    tunable_n = stack.get_tunable_n_array()
    fixed_nk = _precompute_fixed_nk_data(stack)

    reflectance, transmittance = compute_rt_polarized(
        stack, wavelengths, angles, thicknesses, tunable_n, fixed_nk
    )
    reflectance_s, transmittance_s = compute_rt(
        stack, wavelengths, angles, "s", thicknesses, tunable_n, fixed_nk
    )
    reflectance_p, transmittance_p = compute_rt(
        stack, wavelengths, angles, "p", thicknesses, tunable_n, fixed_nk
    )

    np.testing.assert_allclose(reflectance[..., 0], reflectance_s, rtol=1e-6)
    np.testing.assert_allclose(reflectance[..., 1], reflectance_p, rtol=1e-6)
    np.testing.assert_allclose(transmittance[..., 0], transmittance_s, rtol=1e-6)
    np.testing.assert_allclose(transmittance[..., 1], transmittance_p, rtol=1e-6)
