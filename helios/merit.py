"""Combiner route construction and spectral constants.

Provides :func:`build_combiner_pupil_routes` — the standard way to
construct wavelength-resolved, pupil-terminated branch routes for
the Talos combiner — plus shared spectral constants (LED peak
wavelengths, D65 white-balance weights).
"""

from collections.abc import Sequence

import jax.numpy as jnp

from apollo14.route import Route, absorb, branch_path, build_route
from apollo14.system import OpticalSystem
from apollo14.trace import prepare_route
from apollo14.units import nm
from helios.photometry import d65_primary_ratios

# ── PlayNitride microLED peak wavelengths ─────────────────────────────────────

LED_RED = 627.0 * nm
LED_GREEN = 545.0 * nm
LED_BLUE = 446.0 * nm

# Ascending (blue→red) is REQUIRED, not cosmetic: this array is consumed
# directly as a ``jnp.interp`` sample grid for mirror reflectance and as the
# Δλ grid for luminance weighting — both assume ascending wavelengths and
# silently produce wrong results on a descending grid. It also fixes the
# color-axis order of the traced response, so ``D65_WEIGHTS`` below is kept
# index-paired to it.
DEFAULT_WAVELENGTHS = jnp.array([LED_BLUE, LED_GREEN, LED_RED])

# D65 white-balance target: the per-primary *radiance* ratios whose additive
# mix lands on the D65 white point, from the CMF tristimulus solution (see
# helios.photometry.d65_primary_ratios). This is the colorimetrically correct
# target for a 3-primary display — NOT the D65 SPD's power sampled at each
# primary (the old ``[104, 101, 81.8]``), which is unrelated to how the
# primaries mix. Index-paired to DEFAULT_WAVELENGTHS; a radiance simplex
# (sums to 1), which is exactly what the merit's ``d65_weights`` expects.
D65_WEIGHTS = jnp.asarray(d65_primary_ratios(DEFAULT_WAVELENGTHS))


# ── CIE D65 standard illuminant (5 nm intervals, 400–700 nm) ────────────────
#
# Source: CIE 015:2018 / ISO 11664-2 relative spectral power of D65 (100 at
# 560 nm), cross-checked against colour-science 0.4.7 ``SDS_ILLUMINANTS['D65']``
# (identical to 4 decimals). Through the CIE 1931 2° CMFs in
# helios.photometry the 400–700 nm table gives xy = (0.31267, 0.32933), the
# reference value for this truncated range (full 300–780 nm: 0.31271, 0.32902);
# tests/test_photometry.py checks both the values and that white point.
# The 665–700 nm entries were wrong until 2026-12-22 (added in 892bc5c; up to
# 18% low at 700 nm) — 400–660 nm was correct to 2 decimals.

_D65_TABLE_NM = jnp.array([
    400, 405, 410, 415, 420, 425, 430, 435, 440, 445,
    450, 455, 460, 465, 470, 475, 480, 485, 490, 495,
    500, 505, 510, 515, 520, 525, 530, 535, 540, 545,
    550, 555, 560, 565, 570, 575, 580, 585, 590, 595,
    600, 605, 610, 615, 620, 625, 630, 635, 640, 645,
    650, 655, 660, 665, 670, 675, 680, 685, 690, 695, 700,
], dtype=jnp.float32)

_D65_TABLE_SPD = jnp.array([
    82.7549, 87.1204, 91.4860, 92.4589, 93.4318, 90.0570, 86.6823, 95.7736, 104.8650, 110.9360,
    117.0080, 117.4100, 117.8120, 116.3360, 114.8610, 115.3920, 115.9230, 112.3670, 108.8110,
    109.0820, 109.3540, 108.5780, 107.8020, 106.2960, 104.7900, 106.2390, 107.6890, 106.0470,
    104.4050, 104.2250, 104.0460, 102.0230, 100.0000, 98.1671, 96.3342, 96.0611, 95.7880,
    92.2368, 88.6856, 89.3459, 90.0062, 89.8026, 89.5991, 88.6489, 87.6987, 85.4936, 83.2886,
    83.4939, 83.6992, 81.8630, 80.0268, 80.1207, 80.2146, 81.2462, 82.2778, 80.2810, 78.2842,
    74.0027, 69.7213, 70.6652, 71.6091,
], dtype=jnp.float32)

_D65_TABLE_WL = _D65_TABLE_NM * nm


def d65_weights_at(wavelengths: jnp.ndarray) -> jnp.ndarray:
    """Interpolate D65 illuminant at arbitrary wavelengths, normalized to sum to 1.

    Args:
        wavelengths: (N,) wavelengths in internal length units.

    Returns:
        (N,) D65 weights normalized so they sum to 1.
    """
    raw = jnp.interp(wavelengths, _D65_TABLE_WL, _D65_TABLE_SPD)
    return raw / raw.sum()


# ── Route construction helper ────────────────────────────────────────────────

def build_combiner_branch_routes(system: OpticalSystem,
                                 num_mirrors: int = 6,
                                 pupil_name: str = "pupil",
                                 chassis_name: str = "chassis",
                                 include_aperture: bool = True,
                                 ) -> list[Route]:
    """Build unprepared branch routes that terminate on the pupil.

    Returns ``num_mirrors`` routes (one per mirror branch) with
    Atlas materials still in ``FaceSeg`` fields — call
    ``prepare_route(r, wavelength)`` before tracing.

    Set ``include_aperture=False`` to omit the beam-defining stop from the
    path, for systems built without one.
    """
    main_path: list = ["aperture"] if include_aperture else []
    main_path.append((chassis_name, "back"))
    main_path.extend(f"mirror_{i}" for i in range(num_mirrors))
    main_path.append((chassis_name, "front"))

    tail = [(chassis_name, "top"), absorb(pupil_name)]
    return [
        build_route(system, branch_path(main_path, at=f"mirror_{i}", tail=tail))
        for i in range(num_mirrors)
    ]


def build_combiner_pupil_routes(system: OpticalSystem,
                                wavelengths: Sequence[float],
                                num_mirrors: int = 6,
                                pupil_name: str = "pupil",
                                chassis_name: str = "chassis",
                                ) -> list[list[Route]]:
    """Build reflected-branch routes that terminate on the pupil.

    One branch per mirror (reflect off it, exit the chassis, absorb at the
    pupil), wavelength-resolved once per color. The returned list is shaped
    ``(n_wavelengths, num_mirrors)``.
    """
    branch_routes = build_combiner_branch_routes(
        system, num_mirrors, pupil_name, chassis_name)

    return [
        [prepare_route(r, wl) for r in branch_routes]
        for wl in wavelengths
    ]
