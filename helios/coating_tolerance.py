"""Atlas reconstruction and reproducible physical film perturbations."""

# The CLI imports Atlas before helios/JAX to configure the CPU backend.
import jax
import jax.numpy as jnp
import numpy as np
from atlas import Layer
from atlas.core.stack import Stack
from atlas.core.tmm import _precompute_fixed_nk_data, compute_rt_polarized

from apollo14.materials import material_from_name


def perturb_parameters(thicknesses, indices, rng, fraction, sigma, correlation, *,
                       limits_nm=None):
    """One stack draw: bounded uniform thickness error and Gaussian recipe-index error.

    Each film's thickness moves by ``u · limit`` with ``u ~ U(−1, 1)``: one ``u``
    per film (``"independent"``) or one shared by the whole wafer (``"wafer"``).
    The per-film ± limit is ``limits_nm`` when given (e.g. a vendor's absolute
    ±1 nm), else ``fraction · thickness`` — which reproduces the earlier
    relative draws exactly.
    """
    thicknesses = np.asarray(thicknesses, dtype=float)
    if sigma < 0:
        raise ValueError("Require index sigma >= 0")
    if limits_nm is None:
        if fraction < 0 or fraction >= 1:
            raise ValueError("Require 0 <= thickness fraction < 1")
        limits_nm = fraction * thicknesses
    limits_nm = np.broadcast_to(np.asarray(limits_nm, dtype=float), thicknesses.shape)
    if np.any(limits_nm < 0) or np.any(limits_nm >= thicknesses):
        raise ValueError("Thickness limits must be >= 0 and smaller than each film thickness")
    if correlation not in ("independent", "wafer"):
        raise ValueError("Unknown thickness correlation")
    size = thicknesses.shape if correlation == "independent" else (1,)
    thickness_draw = thicknesses + rng.uniform(-1.0, 1.0, size=size) * limits_nm
    index_draw = indices + rng.normal(0, sigma, size=indices.shape)
    return thickness_draw, index_draw


def thickness_limits_nm(record, *, fraction_override=None, nm_override=None,
                        design_fraction=None):
    """Per-film hard ± thickness limit (nm) for one saved mirror record.

    Priority: an absolute CLI override (``nm_override``), a relative CLI
    override (``fraction_override``), the per-layer limits the design saved
    (``thickness_tolerance_plus_minus_nm``, written since the per-manufacturer
    tolerances), and finally the design-wide relative ``design_fraction``
    (older designs). Returns ``(limits, description)``.
    """
    layers = record["result"]["layers"]
    thicknesses = np.array([layer["thickness_nm"] for layer in layers], dtype=float)
    if nm_override is not None:
        return np.full(thicknesses.shape, float(nm_override)), f"±{nm_override:g} nm (override)"
    if fraction_override is not None:
        return (thicknesses * float(fraction_override),
                f"±{100 * fraction_override:g}% of each film (override)")
    saved = [layer.get("thickness_tolerance_plus_minus_nm") for layer in layers]
    if all(value is not None for value in saved):
        saved = np.asarray(saved, dtype=float)
        if np.allclose(saved, saved[0]):
            return saved, f"±{saved[0]:g} nm per film (saved by the design)"
        return saved, (f"±{saved.min():g}–{saved.max():g} nm per film "
                       "(per-layer limits saved by the design)")
    if design_fraction is None:
        raise ValueError("Design saves no thickness tolerance; pass --thickness-nm or "
                         "--thickness-fraction")
    return thicknesses * float(design_fraction), f"±{100 * design_fraction:g}% of each film"


class CoatingModel:
    """Reconstruct a saved stack and validate it before running new tolerances."""

    def __init__(self, record, wavelengths_nm, angles_deg):
        result = record["result"]
        films = []
        for saved in result["layers"]:
            layer = Layer(
                material_from_name(saved["material"]),
                thickness=saved["thickness_nm"],
                refractive_index=saved["refractive_index"],
            )
            value = layer.index_at(550)
            if not np.isclose(value.real, saved["n"], atol=2e-6, rtol=0) or not np.isclose(
                value.imag, saved["k"], atol=2e-6, rtol=0
            ):
                raise ValueError("Atlas material model differs from saved n/k at 550 nm")
            films.append(layer)
        self.stack = Stack([
            Layer(material_from_name(result["incident_medium"])),
            *films,
            Layer(material_from_name(result["substrate"])),
        ])
        self.thicknesses = np.asarray(self.stack.get_thickness_array())
        self.indices = np.asarray(self.stack.get_tunable_n_array())
        self.index_bounds = np.asarray(
            [film.material.n_range for film in films if film.material.is_tunable]
        ).reshape(-1, 2)
        fixed = _precompute_fixed_nk_data(self.stack)

        def evaluate(wavelengths, angles, thicknesses, indices):
            return compute_rt_polarized(
                self.stack, wavelengths, angles, thicknesses, indices, fixed
            )

        self._evaluate = jax.jit(evaluate)
        saved_grid = result["achieved_reflectance"]
        saved_r, saved_t = self._evaluate(
            jnp.asarray(saved_grid["wavelengths_nm"]) * 1e-9,
            jnp.deg2rad(jnp.asarray(saved_grid["angles_deg"])),
            jnp.asarray(self.thicknesses),
            jnp.asarray(self.indices),
        )
        expected_r = np.stack([saved_grid["s_values"], saved_grid["p_values"]], axis=-1)
        expected_t = np.stack(
            [
                result["achieved_transmittance"]["s_values"],
                result["achieved_transmittance"]["p_values"],
            ],
            axis=-1,
        )
        self.reconstruction_error = max(
            float(np.max(np.abs(saved_r - expected_r))), float(np.max(np.abs(saved_t - expected_t)))
        )
        if self.reconstruction_error > 2e-5:
            raise ValueError(
                f"Atlas R/T differs from saved coating by {self.reconstruction_error:g}"
            )
        self.wavelengths_nm = np.asarray(wavelengths_nm)
        self.angles_deg = np.asarray(angles_deg)
        for film in self.stack.layers:
            span = film.material.wavelength_range_m
            if span and (
                self.wavelengths_nm[0] * 1e-9 < span[0] or self.wavelengths_nm[-1] * 1e-9 > span[1]
            ):
                raise ValueError(f"Wavelengths outside {film.material.name} dispersion support")

    def evaluate(self, thicknesses=None, indices=None):
        thicknesses = self.thicknesses if thicknesses is None else thicknesses
        indices = self.indices if indices is None else indices
        r, t = map(
            np.asarray,
            self._evaluate(
                jnp.asarray(self.wavelengths_nm) * 1e-9,
                jnp.deg2rad(jnp.asarray(self.angles_deg)),
                jnp.asarray(thicknesses),
                jnp.asarray(indices),
            ),
        )
        if (
            not np.all(np.isfinite(r))
            or not np.all(np.isfinite(t))
            or np.min(r) < -2e-5
            or np.min(t) < -2e-5
            or np.max(r + t) > 1.00002
        ):
            raise ValueError("Nonphysical/nonfinite Atlas R/T output")
        return r, t

    def outside_index_support(self, indices):
        return int(
            np.count_nonzero(
                (indices < self.index_bounds[:, 0]) | (indices > self.index_bounds[:, 1])
            )
        )
