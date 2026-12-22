"""Ghost penalty — keep mirror reflectances low because ghosts scale with them.

Sun-ray ghosts in the Perseus combiner reach the eye after two mirror
reflections at steep / shallow angles (``visualize_perseus_sun.py``): a first
one at ~60–75° and a last one at ~10–36° in glass. The coating designer
(``examples/design_perseus_mirror_coating.py``) suppresses reflection at those
angles, but the suppression it reaches is roughly **proportional to the display
reflectance the pupil optimizer asks for** (2026-12-17 run, 8 mirrors: the
10–36° mean was ≈ 0.47 × target on 7 of 8 mirrors). A two-reflection ghost
therefore grows roughly as ``R²``.

The coating designer treats each mirror's target reflectance as fixed, so only
the pupil optimizer can trade efficiency against ghosts. This module gives it a
differentiable penalty computed directly from the reflectance curves — no extra
ray trace.

## Math

Luminous (V-weighted) mean reflectance per mirror::

    R̄_m = Σ_k R_m(λ_k) · w_k / Σ_k w_k

Penalty (normalized so a stack at ``reference_reflectance`` scores 1)::

    L_ghost = mean_m ( R̄_m / R_ref ) ^ exponent

``exponent = 2`` (default) models the two-reflection ghost; because it is a
mean of powers, it also penalizes peaks — it prefers spreading reflectance
evenly over a few highly reflective mirrors.

The scaling is empirical (one coating run, Nb2O5/SiO2 films); re-check it with
new coating results before relying on the exact exponent.
"""

from dataclasses import dataclass

import jax.numpy as jnp
import numpy as np

from helios.merit import _D65_TABLE_NM, _D65_TABLE_SPD
from helios.photometry import photopic_v_np


def sun_ghost_visibility_np(wavelengths_nm) -> np.ndarray:
    """How visible a sun ghost is per wavelength: daylight × photopic eye, peak 1.

    ``D65(λ) · V(λ)``, normalized to its maximum over the D65 table range
    (400–700 nm). A reflection R(λ) of sunlight is seen roughly in proportion
    to ``visibility(λ) · R(λ)``: 99% of the visible brightness lies in
    448–665 nm, and 420 nm is ~270× less visible than 550 nm.

    Args:
        wavelengths_nm: wavelengths in **nanometers** (clamped to 400–700 nm
            for D65, which covers every band this is used on).
    """
    wavelengths_nm = np.asarray(wavelengths_nm, dtype=float)
    table_nm = np.asarray(_D65_TABLE_NM, dtype=float)
    table_spd = np.asarray(_D65_TABLE_SPD, dtype=float)
    table_visibility = table_spd * photopic_v_np(table_nm)
    daylight = np.interp(wavelengths_nm, table_nm, table_spd)
    return daylight * photopic_v_np(wavelengths_nm) / table_visibility.max()


@dataclass
class GhostPenaltyConfig:
    """Hyperparameters for :func:`ghost_penalty`.

    Attributes:
        reference_reflectance: Reflectance that scores 1 per mirror, so the
            penalty is O(1) near typical designs (Perseus mirrors: ~5–9%).
        exponent: Power on the normalized reflectance; 2 models a
            two-reflection ghost (∝ R²).
    """

    reference_reflectance: float = 0.05
    exponent: float = 2.0


def mirror_luminous_reflectance(
    curves,
    wavelengths: jnp.ndarray,
    spectral_weights: jnp.ndarray,
) -> jnp.ndarray:
    """``(M,)`` spectrally weighted mean reflectance of each mirror.

    Args:
        curves: batched reflectance curve with a ``sample(wavelengths)``
            method returning ``(M, K)`` (``ConstantCurve`` or
            ``SumOfGaussiansCurve``).
        wavelengths: ``(K,)`` sample grid.
        spectral_weights: ``(K,)`` weights, e.g. photopic luminance weights
            (sunlight ghosts are broadband, so V(λ) is a natural choice).
    """
    reflectance = curves.sample(wavelengths)                       # (M, K)
    spectral_weights = jnp.asarray(spectral_weights)
    return reflectance @ spectral_weights / jnp.sum(spectral_weights)


def ghost_penalty(
    mirror_reflectance: jnp.ndarray,
    config: GhostPenaltyConfig | None = None,
) -> jnp.ndarray:
    """Scalar ghost penalty from ``(M,)`` per-mirror reflectances. Lower is better."""
    if config is None:
        config = GhostPenaltyConfig()
    normalized_reflectance = mirror_reflectance / config.reference_reflectance
    return jnp.mean(normalized_reflectance ** config.exponent)
