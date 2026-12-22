"""Tests for helios.ghost_merit."""

import jax
import jax.numpy as jnp
import numpy as np

from apollo14.spectral import ConstantCurve, SumOfGaussiansCurve
from helios.ghost_merit import (
    GhostPenaltyConfig,
    ghost_penalty,
    mirror_luminous_reflectance,
    sun_ghost_visibility_np,
)

WAVELENGTHS = jnp.linspace(420e-9, 680e-9, 53)


def test_constant_curve_reflectance_is_the_amplitude():
    curves = ConstantCurve(amplitude=jnp.array([0.04, 0.06, 0.09]))
    spectral_weights = jnp.exp(-((WAVELENGTHS - 555e-9) / 50e-9) ** 2)
    reflectance = mirror_luminous_reflectance(curves, WAVELENGTHS, spectral_weights)
    np.testing.assert_allclose(reflectance, [0.04, 0.06, 0.09], rtol=1e-6)


def test_weights_select_the_reflecting_band():
    # One Gaussian bump at 450 nm; weights only at 450 nm see it, weights at
    # 650 nm see (almost) nothing.
    curves = SumOfGaussiansCurve(amplitude=jnp.array([[0.1]]), sigma=jnp.array([[10e-9]]),
                                 centers=jnp.array([[450e-9]]))
    at_blue = jnp.where(jnp.abs(WAVELENGTHS - 450e-9) < 3e-9, 1.0, 0.0)
    at_red = jnp.where(jnp.abs(WAVELENGTHS - 650e-9) < 3e-9, 1.0, 0.0)
    assert float(mirror_luminous_reflectance(curves, WAVELENGTHS, at_blue)[0]) > 0.09
    assert float(mirror_luminous_reflectance(curves, WAVELENGTHS, at_red)[0]) < 1e-6


def test_penalty_is_one_at_reference_and_quadratic():
    config = GhostPenaltyConfig(reference_reflectance=0.05, exponent=2.0)
    np.testing.assert_allclose(ghost_penalty(jnp.full((8,), 0.05), config), 1.0, rtol=1e-6)
    np.testing.assert_allclose(ghost_penalty(jnp.full((8,), 0.10), config), 4.0, rtol=1e-6)


def test_penalty_prefers_even_reflectance_at_equal_total():
    config = GhostPenaltyConfig()
    even = ghost_penalty(jnp.array([0.06, 0.06]), config)
    uneven = ghost_penalty(jnp.array([0.03, 0.09]), config)
    assert float(uneven) > float(even)


def test_penalty_gradient_flows_to_amplitudes():
    spectral_weights = jnp.ones_like(WAVELENGTHS)

    def penalty_of(amplitude):
        reflectance = mirror_luminous_reflectance(
            ConstantCurve(amplitude=amplitude), WAVELENGTHS, spectral_weights)
        return ghost_penalty(reflectance)

    gradient = jax.grad(penalty_of)(jnp.array([0.05, 0.10]))
    # d/dR mean((R/0.05)²) = 2R / (0.05² · M) with M = 2
    np.testing.assert_allclose(gradient, [0.05 / 0.0025, 0.10 / 0.0025], rtol=1e-5)


def test_sun_ghost_visibility_peaks_near_550_and_falls_at_the_edges():
    wavelengths_nm = np.arange(400.0, 701.0, 1.0)
    visibility = sun_ghost_visibility_np(wavelengths_nm)
    assert abs(float(visibility.max()) - 1.0) < 1e-3
    assert 540 <= wavelengths_nm[visibility.argmax()] <= 560
    # Blue/red edges are almost invisible relative to the peak.
    assert float(sun_ghost_visibility_np([420.0])[0]) < 0.01
    assert float(sun_ghost_visibility_np([680.0])[0]) < 0.02


def test_sun_ghost_visibility_holds_99_percent_in_448_to_665():
    wavelengths_nm = np.arange(400.0, 701.0, 0.5)
    visibility = sun_ghost_visibility_np(wavelengths_nm)
    inside = (wavelengths_nm >= 448) & (wavelengths_nm <= 665)
    assert 0.985 <= visibility[inside].sum() / visibility.sum() <= 0.995
