"""Pupil optimization driver — Perseus combiner, per-color RGB reflectance.

The Perseus analogue of :mod:`examples.optimize_pupil_rgb`. It optimizes the
**library Perseus** system (:func:`helios.perseus_params.build_parametrized_perseus`
— the differentiable counterpart of :func:`apollo14.perseus.build_perseus_system`)
rather than the flat/Talos cascade:

- **Tilted mirror stack** inside a 3.0 mm chassis, with the Perseus rigid-body
  tilts baked into the builder (pantoscopic tilt about the combiner center,
  projector leaning ``PERSEUS_PROJECTOR_TILT`` ≈ 13.4° into it). Every system
  is built by :func:`build_system`, which ``examples/visualize_perseus.py`` also
  uses, so the visualization shows exactly this system. Mirror spacing follows
  the ``PERSEUS_WAFER_THICKNESS`` wafer pitch projected at the 39.7° cut angle.
- **Reflectance model** — ``CURVE_MODE`` selects ``"rgb"`` (per-mirror 5-band
  :class:`~apollo14.spectral.SumOfGaussiansCurve`, two phases, white-balanced)
  or ``"flat"`` (one wavelength-uniform
  :class:`~apollo14.spectral.ConstantCurve` scalar per mirror, a single target
  phase — like ``optimize_pupil_flat``).
- **Frozen spacings** — the mirror gaps are frozen (never optimized), so hard
  nearest-neighbor binning suffices (no soft/bilinear binning, no gradients).

Phases (``"rgb"`` runs both; ``"flat"`` runs phase 1 only):

1. **Target** — pull every eyebox cell to the per-cell brightness target
   (symmetric squared error). Shape (color) term off.
2. **Target + shape** — hold brightness while polishing spectrum-preservation
   (``response(cell, fov, λ) ∝ W(λ)``), which is D65 white for this panel.

Optional **ghost penalty** (``GHOST_WEIGHT`` > 0, :mod:`helios.ghost_merit`),
added in every phase: penalizes high mirror reflectance, since sun ghosts
scale ~R² with it — a brightness-vs-ghost trade, off by default.

The one geometry knob that differs from the Talos drivers is the field of
view: Perseus is scanned over ``±5° × ±6°`` (10° about world-x, 12° about the
in-plane perpendicular) — the FOV established for this combiner.

Run::

    python examples/optimize_pupil_perseus.py
"""

import dataclasses
import json
from datetime import datetime
from pathlib import Path

import jax
import jax.numpy as jnp
from atlas import Materials

from apollo14.binning import make_sample_lattice
from apollo14.combiner import compensated_reflectances
from apollo14.elements.pupil import RectangularPupil
from apollo14.geometry import planar_grid_points
from apollo14.materials import agc_m074
from apollo14.perseus import (
    PERSEUS_BEAM_HEIGHT,
    PERSEUS_BEAM_WIDTH,
    PERSEUS_CHASSIS_Z,
    PERSEUS_EYEBOX_SIZE,
    PERSEUS_FOV_AROUND_PROJECTOR_Y,
    PERSEUS_FOV_AROUND_X,
    PERSEUS_LIGHT_POSITION,
    PERSEUS_MIRROR_STACK_SPAN,
    PERSEUS_NUM_MIRRORS,
    PERSEUS_PROJECTOR_DIRECTION,
    perseus_design_parameters,
    spacings_for_count,
)
from apollo14.projector import FovGrid, PlayNitrideLed
from apollo14.spectral import ConstantCurve, SumOfGaussiansCurve
from apollo14.trace import prepare_route
from apollo14.units import deg, mm, nm
from helios.adam import AdamConfig, adam_init, adam_step
from helios.combiner_params import CombinerParams, ParamBounds, fwhm_to_sigma
from helios.eyebox import trace_branch_over_fov
from helios.ghost_merit import GhostPenaltyConfig, ghost_penalty, mirror_luminous_reflectance
from helios.io import (
    ScanConfig,
    save_optimization_report,
    save_run,
    save_system_snapshot,
)
from helios.jax_cache import enable_jax_compilation_cache
from helios.merit import build_combiner_branch_routes
from helios.perseus_params import build_parametrized_perseus
from helios.photometry import luminance_weights as photopic_luminance_weights
from helios.pupil_merit import PupilMeritConfig, merit_breakdown, pupil_merit
from helios.reports.eyebox_coverage import render_eyebox_coverage_report, trace_eyebox_hits
from helios.reports.pupil_report import render_pupil_report

# Persistent JIT cache survives across runs so successive optimizations
# skip the multi-second compile. Cache dir auto-detects from
# ``$XDG_CACHE_HOME`` or ``~/.cache``, so the script is portable.
enable_jax_compilation_cache()

# ── Perseus geometry (fixed; the builder holds the tilts/chassis) ───────────
# num_mirrors, chassis depth and mirror spacing come from the Perseus library
# constants, so this driver optimizes exactly the system build_perseus_system
# builds (see build_system, shared with examples/visualize_perseus.py).
# Spacing follows the manufactured wafer pitch and is frozen (not optimized).
NUM_MIRRORS = PERSEUS_NUM_MIRRORS          # ← tune the mirror count here
CHASSIS_Z = PERSEUS_CHASSIS_Z              # 3.0 mm full combiner depth
# COMBINER_MATERIAL = agc_m074              # Atlas glass used for tracing and saved systems
COMBINER_MATERIAL = Materials.schott.BASF2
FROZEN_SPACINGS = spacings_for_count(NUM_MIRRORS)   # (M-1,) wafer-pitch gaps
SEED_SPACING = PERSEUS_MIRROR_STACK_SPAN / (NUM_MIRRORS - 1)   # per-mirror gap

# Spacings are NOT a design variable here — only the reflectance curves are.
# Frozen spacings ⇒ hard nearest-neighbor binning is sufficient.
OPTIMIZE_SPACINGS = False

# Reflectance model:
#   "rgb"  — each mirror is a 5-band SumOfGaussiansCurve (amplitude + width per
#            band), optimized in two phases (target, then target + spectrum-
#            preserving shape) for white balance. Like optimize_pupil_rgb.
#   "flat" — each mirror is a single wavelength-uniform ConstantCurve scalar,
#            optimized in ONE target phase (a flat mirror preserves the panel's
#            spectrum, so there is no color term). Like optimize_pupil_flat.
CURVE_MODE = "flat"   # "rgb" | "flat"

# ── Eyebox target region (pre-defined, fixed) ───────────────────────────────
# The Perseus target eyebox: an 8×8 mm square on the pupil plane, 1×1 mm cells.

EYEBOX_HALF_X = PERSEUS_EYEBOX_SIZE / 2      # 4 mm → 8 mm full width on x
EYEBOX_HALF_Y = PERSEUS_EYEBOX_SIZE / 2      # 4 mm → 8 mm full width on y
EYEBOX_NX, EYEBOX_NY = 8, 8                  # 64 cells, exactly 1×1 mm each

# Perseus FOV: 10° about world-x, 12° about the in-plane perpendicular axis.
X_FOV = PERSEUS_FOV_AROUND_X
Y_FOV = PERSEUS_FOV_AROUND_PROJECTOR_Y

# ── Single broadband projector (panel's calibrated white) ─────────────────
# Aimed along the Perseus beam axis (tilted PERSEUS_PROJECTOR_TILT into the
# combiner), so its rays enter through the aperture the builder places on the
# same axis — the exact projector the visualization uses.

# Cell-centred beam sampling: endpoint-inclusive rows sit on the beam edges the
# aperture clips, biasing throughput low (8.05% vs a converged ~9.5% at 25×5 on
# the 0.75 mm / N-BASF2 geometry, 2026-11-15). Cell-centred is converged within
# ±1% already at 25×5, so the optimizer keeps this cheap grid.
PROJECTOR_CELL_CENTERED = True
PROJECTOR_NX, PROJECTOR_NY = 25, 5
ANGULAR_STEPS_X, ANGULAR_STEPS_Y = 8, 8

PROJECTOR_DIRECTION = PERSEUS_PROJECTOR_DIRECTION

PROJECTOR = PlayNitrideLed.create_broadband(
    position=PERSEUS_LIGHT_POSITION, direction=PROJECTOR_DIRECTION,
    beam_width=PERSEUS_BEAM_WIDTH, beam_height=PERSEUS_BEAM_HEIGHT,
    nx=PROJECTOR_NX, ny=PROJECTOR_NY, cell_centered=PROJECTOR_CELL_CENTERED,
)

# ── Wavelength sampling ─────────────────────────────────────────────────────
# Optimize the specified useful projector band. Efficiency is therefore an
# in-band (420–680 nm) photometric efficiency; panel power outside this band is
# intentionally excluded from both the delivered flux and input-flux denominator.

SPECTRAL_THRESHOLD = None
SPECTRAL_SAMPLES = 400
TARGET_WAVELENGTH_MIN_NM = 420.0
TARGET_WAVELENGTH_MAX_NM = 680.0

_spec_wls, _spec_rad = PROJECTOR.spectrum
_w_lo = TARGET_WAVELENGTH_MIN_NM * nm
_w_hi = TARGET_WAVELENGTH_MAX_NM * nm
if _w_lo < float(_spec_wls[0]) or _w_hi > float(_spec_wls[-1]):
    raise ValueError(
        "Target wavelength interval must lie inside the measured panel spectrum")
TRACE_WAVELENGTHS = jnp.linspace(_w_lo, _w_hi, SPECTRAL_SAMPLES)


def build_system(params: CombinerParams, probe_wavelengths=None):
    """The optimized Perseus system for ``params`` — the single place it is built.

    Every system this script traces or saves comes from here, and
    ``examples/visualize_perseus.py`` imports it, so the visualization always
    shows exactly the system being optimized. ``probe_wavelengths`` is the grid
    each mirror's curve is sampled on (default: the optimization grid).
    """
    return build_parametrized_perseus(
        params, glass_material=COMBINER_MATERIAL, chassis_z=CHASSIS_Z,
        probe_wavelengths=(TRACE_WAVELENGTHS if probe_wavelengths is None
                           else probe_wavelengths))

# ── Spectrum-preserving shape target ───────────────────────────────────────
# Match the response to the projector's own (peak-normalized) emission shape —
# already calibrated to D65 — which is satisfiable for a 3-band panel, unlike
# chasing a continuous D65 SPD. At valley wavelengths both response and target
# are small, so the shape residual stays bounded.

_W_AT_TRACE = jnp.interp(TRACE_WAVELENGTHS, _spec_wls, _spec_rad)
SHAPE_TARGET = _W_AT_TRACE / _W_AT_TRACE.sum()

# Photopic V·Δλ·K_m weights at the trace wavelengths (uniform spacing, so
# ``mean(diff)`` inside ``photopic_luminance_weights`` is the actual Δλ).
LUMINANCE_TRACE_WEIGHTS = photopic_luminance_weights(TRACE_WAVELENGTHS)

# ── Per-cell brightness target ─────────────────────────────────────────────

NUM_EYEBOX_CELLS = EYEBOX_NX * EYEBOX_NY
EYEBOX_TARGET = 0.10                 # photometric, in-band (420–680 nm) eyebox efficiency
PER_CELL_TARGET = EYEBOX_TARGET / NUM_EYEBOX_CELLS


# ── Merit & tracer configuration ────────────────────────────────────────────

FOV_GRID = FovGrid(PROJECTOR_DIRECTION, X_FOV, Y_FOV,
                   num_x=ANGULAR_STEPS_X, num_y=ANGULAR_STEPS_Y)

# Phase 1: pull every cell to the brightness target (symmetric squared error).
# Shape term off — color balance is phase 2's job.
merit_cfg_phase1 = PupilMeritConfig(
    target_relative=PER_CELL_TARGET,
    d65_weights=SHAPE_TARGET,
    luminance_weights=LUMINANCE_TRACE_WEIGHTS,
    weight_target=1.0,
    weight_shape=0.0,
    asymmetric_target=False,
)

# Phase 2: hold brightness while polishing spectrum-preservation. The two terms
# have very different natural magnitudes (target ~1e-2, shape ~1e-5 once phase 1
# has produced an approximately spectrum-preserving design), so a large
# weight_shape rebalances the gradient so shape can actually drive deviation
# down. Tune downward (1e4, 1e3) if L_target rises during phase 2.
merit_cfg_phase2 = PupilMeritConfig(
    target_relative=PER_CELL_TARGET,
    d65_weights=SHAPE_TARGET,
    luminance_weights=LUMINANCE_TRACE_WEIGHTS,
    weight_target=1.0,
    weight_shape=100000.0,
    asymmetric_target=False,
)

# Ghost penalty (helios.ghost_merit): sun ghosts scale ~R² with each mirror's
# reflectance, and only this optimizer sets the reflectances — the coating
# designer takes them as fixed targets. 0 disables it (efficiency/uniformity
# only). It is a brightness-vs-ghost trade: the phase-1 target loss is ~1e-2
# and the penalty ~1–3 for 5–9% mirrors, so sweep e.g. 1e-4, 1e-3, 1e-2 and
# watch mean_brightness_rel drop as the ghosts do. Applied in every phase.
GHOST_WEIGHT = 1e-3
GHOST_CONFIG = GhostPenaltyConfig(reference_reflectance=0.05, exponent=2.0)

if CURVE_MODE == "flat":
    # Flat (ConstantCurve): only the per-mirror amplitude is a design variable.
    bounds = ParamBounds(amplitude_min=0.0, amplitude_max=0.20)
else:
    # RGB (SumOfGaussiansCurve): amplitude + Gaussian width (FWHM) per band.
    bounds = ParamBounds(amplitude_max=0.25, fwhm_max_nm=15, fwhm_min_nm=5)


# ── Reference input flux (photometric, matches luminance_weights) ──────────

NUM_RAYS = PROJECTOR_NX * PROJECTOR_NY
INPUT_FLUX = float(NUM_RAYS * jnp.sum(_W_AT_TRACE * LUMINANCE_TRACE_WEIGHTS))

# Denser, independent sampling used only after optimization. This catches
# designs that overfit the coarser optimization grids without multiplying the
# cost of every gradient step.
VALIDATION_PROJECTOR_NX, VALIDATION_PROJECTOR_NY = 41, 9
VALIDATION_ANGULAR_STEPS_X, VALIDATION_ANGULAR_STEPS_Y = 12, 12
VALIDATION_SPECTRAL_SAMPLES = 800

VALIDATION_PROJECTOR = PlayNitrideLed.create_broadband(
    position=PERSEUS_LIGHT_POSITION, direction=PROJECTOR_DIRECTION,
    beam_width=PERSEUS_BEAM_WIDTH, beam_height=PERSEUS_BEAM_HEIGHT,
    nx=VALIDATION_PROJECTOR_NX, ny=VALIDATION_PROJECTOR_NY,
    cell_centered=PROJECTOR_CELL_CENTERED,
)
VALIDATION_FOV_GRID = FovGrid(
    PROJECTOR_DIRECTION, X_FOV, Y_FOV,
    num_x=VALIDATION_ANGULAR_STEPS_X, num_y=VALIDATION_ANGULAR_STEPS_Y,
)
VALIDATION_WAVELENGTHS = jnp.linspace(
    _w_lo, _w_hi, VALIDATION_SPECTRAL_SAMPLES)
_W_AT_VALIDATION = jnp.interp(
    VALIDATION_WAVELENGTHS, _spec_wls, _spec_rad)
VALIDATION_LUMINANCE_WEIGHTS = photopic_luminance_weights(
    VALIDATION_WAVELENGTHS)
VALIDATION_INPUT_FLUX = float(
    VALIDATION_PROJECTOR_NX * VALIDATION_PROJECTOR_NY
    * jnp.sum(_W_AT_VALIDATION * VALIDATION_LUMINANCE_WEIGHTS))
VALIDATION_SHAPE_TARGET = _W_AT_VALIDATION / _W_AT_VALIDATION.sum()

# ── Eye-pupil moving-window aggregation ───────────────────────────────────
# Each merit cell represents what a ~3 mm eye-pupil would see at that eyebox
# point: a (K × K)-cell mean convolution of the fine-binned response. The
# sample grid is padded by ``KERNEL_SIZE_CELLS // 2`` cells per side so a
# ``mode="valid"`` convolution outputs exactly the (EYEBOX_NY, EYEBOX_NX) grid.

KERNEL_SIZE_CELLS = 3
PADDING_CELLS = KERNEL_SIZE_CELLS // 2

_ref_system = build_system(CombinerParams.initial(num_mirrors=NUM_MIRRORS))
_pupil = next(e for e in _ref_system.elements if isinstance(e, RectangularPupil))

# Cell-centered convention: NX × NY equal cells exactly tile the half-extent box.
_CELL_PITCH_X = 2 * EYEBOX_HALF_X / EYEBOX_NX
_CELL_PITCH_Y = 2 * EYEBOX_HALF_Y / EYEBOX_NY

SAMPLE_HALF_X = EYEBOX_HALF_X + PADDING_CELLS * _CELL_PITCH_X
SAMPLE_HALF_Y = EYEBOX_HALF_Y + PADDING_CELLS * _CELL_PITCH_Y
SAMPLE_NX = EYEBOX_NX + 2 * PADDING_CELLS
SAMPLE_NY = EYEBOX_NY + 2 * PADDING_CELLS

# Points the tracer bins onto: the padded sample grid, cell-centered. After
# binning we convolve with the (KERNEL × KERNEL) mean kernel and the result
# lives on the inner (EYEBOX_NY, EYEBOX_NX) grid — what the merit consumes.
EYEBOX_POINTS = planar_grid_points(
    _pupil.position, _pupil.normal,
    SAMPLE_HALF_X, SAMPLE_HALF_Y, SAMPLE_NX, SAMPLE_NY,
    cell_centered=True,
)   # (SAMPLE_NX * SAMPLE_NY, 3)
EYEBOX_LATTICE = make_sample_lattice(
    _pupil.position, _pupil.normal,
    SAMPLE_HALF_X, SAMPLE_HALF_Y, SAMPLE_NX, SAMPLE_NY)
_cell_mask_2d = jnp.ones((EYEBOX_NY, EYEBOX_NX))
CELL_MASK = _cell_mask_2d.reshape(-1)


def _window_mean(arr: jnp.ndarray, ny: int, nx: int,
                 kernel_size: int) -> jnp.ndarray:
    """Apply a (kernel × kernel) mean filter along the leading spatial axis.

    Args:
        arr: ``(ny * nx, …)`` row-major flat spatial axis. Trailing dims are
            preserved untouched.
        ny, nx: shape of the spatial axis before flattening.
        kernel_size: side length of the square mean kernel, in cells.

    Returns:
        ``((ny - K + 1) * (nx - K + 1), …)`` — same trailing dims, the
        spatial axis convolved with ``mode="valid"``.
    """
    if kernel_size <= 1:
        return arr
    other_shape = arr.shape[1:]
    arr_2d = arr.reshape(ny, nx, *other_shape)
    window_dims = (kernel_size, kernel_size) + (1,) * len(other_shape)
    strides = (1, 1) + (1,) * len(other_shape)
    summed = jax.lax.reduce_window(
        arr_2d, 0.0, jax.lax.add, window_dims, strides, "VALID")
    averaged = summed / (kernel_size * kernel_size)
    out_ny = ny - kernel_size + 1
    out_nx = nx - kernel_size + 1
    return averaged.reshape(out_ny * out_nx, *other_shape)


# ── Loss function ───────────────────────────────────────────────────────────


def _compute_spectral_response_for(
    params: CombinerParams,
    projector,
    directions: jnp.ndarray,
    wavelengths: jnp.ndarray,
) -> jnp.ndarray:
    """Trace a projector over an explicit direction/wavelength grid.

    Returns ``(S, A, N)`` per-wavelength radiance — the shape the merit and
    report both expect. Spacings are frozen, so bounded hard nearest-neighbor
    binning is used: hits beyond the padded sample grid contribute zero.
    """
    system = build_system(params, probe_wavelengths=wavelengths)
    branch_routes = build_combiner_branch_routes(
        system, num_mirrors=NUM_MIRRORS,
    )
    def trace_one_wavelength(_, wavelength):
        binned = jnp.zeros((directions.shape[0], EYEBOX_POINTS.shape[0]))
        for route in branch_routes:
            prepared = prepare_route(route, wavelength)
            binned = binned + trace_branch_over_fov(
                prepared, projector, EYEBOX_POINTS, wavelength,
                directions,
                bounded_lattice=EYEBOX_LATTICE,
                vmap_directions=True)  # (A, S_sample); A=64 fits comfortably
        # (S_sample, A) → moving-window mean → (S_eyebox, A). Windowing inside
        # the scan body keeps the per-iteration activation tape at eyebox size.
        windowed = _window_mean(
            binned.T, SAMPLE_NY, SAMPLE_NX, KERNEL_SIZE_CELLS)
        return None, windowed  # (S_eyebox, A)

    # ``jax.checkpoint`` rematerializes each wavelength's forward during
    # backward instead of saving the full per-(wavelength, direction, ray,
    # cell) activation tape.
    _, all_responses = jax.lax.scan(
        jax.checkpoint(trace_one_wavelength), None, wavelengths)  # (N, S_eyebox, A)
    return jnp.transpose(all_responses, (1, 2, 0))  # (S_eyebox, A, N)


def _compute_spectral_response(params: CombinerParams) -> jnp.ndarray:
    """Trace on the optimization sampling grid."""
    return _compute_spectral_response_for(
        params, PROJECTOR, FOV_GRID.flat_directions, TRACE_WAVELENGTHS)


def _mirror_reflectance(params: CombinerParams, wavelengths=None,
                        spectral_weights=None) -> jnp.ndarray:
    """``(M,)`` photopic-weighted mean reflectance of each mirror."""
    return mirror_luminous_reflectance(
        params.curves,
        TRACE_WAVELENGTHS if wavelengths is None else wavelengths,
        LUMINANCE_TRACE_WEIGHTS if spectral_weights is None else spectral_weights)


def _ghost_term(params: CombinerParams) -> jnp.ndarray:
    return ghost_penalty(_mirror_reflectance(params), GHOST_CONFIG)


def loss_fn_phase1(params: CombinerParams) -> jnp.ndarray:
    response = _compute_spectral_response(params)
    loss = pupil_merit(response, INPUT_FLUX, merit_cfg_phase1, cell_mask=CELL_MASK)
    return loss + GHOST_WEIGHT * _ghost_term(params) if GHOST_WEIGHT else loss


def loss_fn_phase2(params: CombinerParams) -> jnp.ndarray:
    response = _compute_spectral_response(params)
    loss = pupil_merit(response, INPUT_FLUX, merit_cfg_phase2, cell_mask=CELL_MASK)
    return loss + GHOST_WEIGHT * _ghost_term(params) if GHOST_WEIGHT else loss


def _with_ghost(breakdown: dict, params: CombinerParams, wavelengths=None,
                spectral_weights=None) -> dict:
    """Add the ghost term (and its share of the total) to a merit breakdown."""
    mirror_reflectance = _mirror_reflectance(params, wavelengths, spectral_weights)
    ghost = ghost_penalty(mirror_reflectance, GHOST_CONFIG)
    return {**breakdown,
            "total": breakdown["total"] + GHOST_WEIGHT * ghost,
            "ghost": ghost,
            "max_mirror_reflectance": jnp.max(mirror_reflectance)}


def breakdown_fn(params: CombinerParams, merit_cfg: PupilMeritConfig) -> dict:
    response = _compute_spectral_response(params)
    return _with_ghost(
        merit_breakdown(response, INPUT_FLUX, merit_cfg, cell_mask=CELL_MASK), params)


value_and_grad_phase1 = jax.jit(jax.value_and_grad(loss_fn_phase1))
value_and_grad_phase2 = jax.jit(jax.value_and_grad(loss_fn_phase2))


def _freeze_spacings(grad: CombinerParams) -> CombinerParams:
    """Zero the spacing gradient — the geometry is fixed by design."""
    return grad._replace(spacings=jnp.zeros_like(grad.spacings))


def _clip(params: CombinerParams) -> CombinerParams:
    """Clip curves into bounds and re-pin spacings to their frozen value.

    Flat curves clip the single amplitude; RGB curves use ``bounds.clip``
    (amplitude + σ). Either way ``FROZEN_SPACINGS`` is re-injected so the frozen
    geometry stays exact (``bounds.clip`` would otherwise rescale spacings).
    """
    if CURVE_MODE == "flat":
        clipped_amp = jnp.clip(params.curves.amplitude,
                               bounds.amplitude_min, bounds.amplitude_max)
        return params._replace(spacings=FROZEN_SPACINGS,
                               curves=ConstantCurve(amplitude=clipped_amp))
    clipped = bounds.clip(params)
    return clipped._replace(spacings=FROZEN_SPACINGS)


# ── Adam optimizer ──────────────────────────────────────────────────────────

PHASE1_STEPS = 150
PHASE2_STEPS = 100

adam_cfg_phase1 = AdamConfig(peak_lr=3e-3, warmup_steps=20, num_steps=PHASE1_STEPS)
# Phase 2 polishes the shape term in a flat region; drop the LR so Adam's
# 1/sqrt(variance) step actually descends instead of dithering.
adam_cfg_phase2 = AdamConfig(peak_lr=5e-4, warmup_steps=10, num_steps=PHASE2_STEPS)


# ── Curve-mode helpers (flat ConstantCurve vs RGB SumOfGaussiansCurve) ──────

# 5-band RGB reflectance basis (fixed centers): R/G/B primaries (446, 545,
# 627 nm) plus two intermediates (490, 590 nm) so a per-mirror curve can be
# near-wavelength-flat at a modest FWHM without one Gaussian bridging the R–B gap.
_RGB_CENTERS = jnp.array([446.0, 490.0, 545.0, 590.0, 627.0]) * nm


def _warm_start_amps() -> jnp.ndarray:
    """Talos cascade-compensation seed amplitudes ``(M,)``.

    Each mirror's absolute reflected fraction of the original beam is equal
    (``ratio / (1 - i·ratio)``), so downstream mirrors start higher to offset
    upstream transmission losses. Pick-off scaled to the mirror count.
    """
    base_ratio = 0.05 * 6 / NUM_MIRRORS
    return compensated_reflectances(
        base_ratio, NUM_MIRRORS, num_samples=1).reshape(-1).astype(jnp.float32)


def _build_initial_params() -> CombinerParams:
    """Warm-started initial design for the selected ``CURVE_MODE``."""
    amps = _warm_start_amps()   # (M,)
    if CURVE_MODE == "flat":
        return CombinerParams(spacings=FROZEN_SPACINGS,
                              curves=ConstantCurve(amplitude=amps))
    seed = CombinerParams.initial(
        num_mirrors=NUM_MIRRORS, amplitude=float(amps.mean()), width_nm=80,
        spacing_mm=float(SEED_SPACING / mm), centers=_RGB_CENTERS)
    return seed._replace(
        spacings=FROZEN_SPACINGS,
        curves=SumOfGaussiansCurve(
            amplitude=jnp.broadcast_to(amps[:, None],
                                       seed.curves.amplitude.shape),
            sigma=seed.curves.sigma,
            centers=seed.curves.centers,
        ),
    )


def _ceiling_params(template: CombinerParams) -> CombinerParams:
    """All-mirrors-at-max design, for the brightness-ceiling diagnostic."""
    if CURVE_MODE == "flat":
        curves = ConstantCurve(amplitude=jnp.full_like(
            template.curves.amplitude, bounds.amplitude_max))
    else:
        curves = SumOfGaussiansCurve(
            amplitude=jnp.full_like(template.curves.amplitude, bounds.amplitude_max),
            sigma=jnp.full_like(template.curves.sigma,
                                fwhm_to_sigma(bounds.fwhm_max_nm * nm)),
            centers=template.curves.centers)
    return CombinerParams(spacings=template.spacings, curves=curves)


def _num_design_vars(params: CombinerParams) -> int:
    if CURVE_MODE == "flat":
        return int(params.curves.amplitude.size)
    return int(params.curves.amplitude.size + params.curves.sigma.size)


def _print_final_curves(params: CombinerParams) -> None:
    """Print optimized reflectance per mirror + a bounds-pegged diagnostic."""
    if CURVE_MODE == "flat":
        print("Final flat reflectance per mirror:")
        for mirror_idx in range(NUM_MIRRORS):
            print(f"  m{mirror_idx}: {float(params.curves.amplitude[mirror_idx]):.4f}")
        pegged_lo = int(jnp.sum(params.curves.amplitude <= bounds.amplitude_min + 1e-4))
        pegged_hi = int(jnp.sum(params.curves.amplitude >= bounds.amplitude_max - 1e-4))
        print(f"\nReflectances at a bound: {pegged_lo} at lower / "
              f"{pegged_hi} at upper ({bounds.amplitude_min}–{bounds.amplitude_max})")
        return
    print("Final amplitudes per mirror (per basis):")
    for mirror_idx in range(NUM_MIRRORS):
        row = "  ".join(f"{float(a):.4f}" for a in params.curves.amplitude[mirror_idx])
        print(f"  m{mirror_idx}: {row}")
    print("Final widths per mirror (nm):")
    for mirror_idx in range(NUM_MIRRORS):
        row = "  ".join(f"{float(w) / nm:.1f}" for w in params.curves.sigma[mirror_idx])
        print(f"  m{mirror_idx}: {row}")
    sigma_max = fwhm_to_sigma(bounds.fwhm_max_nm * nm)
    amp_pegged = int(jnp.sum(params.curves.amplitude >= bounds.amplitude_max - 1e-4))
    sigma_pegged = int(jnp.sum(params.curves.sigma >= sigma_max - 1e-4))
    print("\nParameters at upper bound:")
    print(f"  amplitudes: {amp_pegged} / {params.curves.amplitude.size} "
          f"(at {bounds.amplitude_max})")
    print(f"  sigmas:     {sigma_pegged} / {params.curves.sigma.size} "
          f"(at FWHM {bounds.fwhm_max_nm:.1f} nm)")


# ── Run ─────────────────────────────────────────────────────────────────────

def _print_breakdown(label, bd):
    print(f"\n{label}: {float(bd['total']):.5f}")
    print(f"  target={float(bd['target']):.5f}  "
          f"shape={float(bd['shape']):.5f}  "
          f"ghost={float(bd['ghost']):.4f} (weight {GHOST_WEIGHT:g}, "
          f"max mirror R={float(bd['max_mirror_reflectance']):.4f})")
    print(f"  brightness mean_rel={float(bd['mean_brightness_rel']):.5f}  "
          f"std_rel={float(bd['brightness_std_rel']):.5f}  "
          f"min_rel={float(bd['min_brightness_rel']):.5f}  "
          f"max_rel={float(bd['max_brightness_rel']):.5f}")


RUNS_ROOT = Path("examples/reports/optimize_pupil_perseus")

# ── Eyebox beam-coverage report ─────────────────────────────────────────────
# Where every ray of the final design lands on the pupil, per FOV angle, to spot
# gaps between mirror footprints. Traced with a denser copy of PROJECTOR (same
# beam, placement and sampling mode) so both ray spacings on the pupil stay
# below a coverage cell; the report measures them and warns otherwise.
COVERAGE_RAYS_X, COVERAGE_RAYS_Y = 41, 15
COVERAGE_CELL_MM = 0.5
COVERAGE_WAVELENGTH = 550.0 * nm


def write_eyebox_coverage_report(run_dir: Path, params: CombinerParams) -> Path:
    """Trace ``params``' system over FOV_GRID and write eyebox_coverage.html."""
    system = build_system(params)
    pupil = next(element for element in system.elements
                 if isinstance(element, RectangularPupil))
    projector = dataclasses.replace(PROJECTOR, nx=COVERAGE_RAYS_X, ny=COVERAGE_RAYS_Y)
    hits = trace_eyebox_hits(
        projector, FOV_GRID,
        build_combiner_branch_routes(system, num_mirrors=NUM_MIRRORS),
        pupil, COVERAGE_WAVELENGTH)
    path = run_dir / "eyebox_coverage.html"
    stats = render_eyebox_coverage_report(
        path, hits, num_mirrors=NUM_MIRRORS,
        eyebox_half_u_mm=float(EYEBOX_HALF_X / mm),
        eyebox_half_v_mm=float(EYEBOX_HALF_Y / mm),
        cell_size_mm=COVERAGE_CELL_MM,
        description=(f"{NUM_MIRRORS} mirrors, {COVERAGE_RAYS_X}×{COVERAGE_RAYS_Y} rays per "
                     f"FOV angle ({'cell-centred' if projector.cell_centered else 'endpoint'}), "
                     f"{COVERAGE_WAVELENGTH / nm:.0f} nm, run {run_dir.name}."))
    covered = stats["covered_fraction"]
    column_step, row_step = stats["ray_steps_mm"]
    print(f"Eyebox coverage ({COVERAGE_CELL_MM:g} mm cells, ray spacing "
          f"{column_step:.3f} × {row_step:.3f} mm): worst {100 * covered.min():.1f}%, "
          f"mean {100 * covered.mean():.1f}%, {int((covered < 1).sum())}/{len(covered)} "
          f"FOV angles with gaps")
    return path


def _save_best_result(run_dir: Path, phase: str, step: int, loss: float,
                      params: CombinerParams) -> Path:
    """Atomically update a phase's best-parameter checkpoint."""
    curve = {
        "type": type(params.curves).__name__,
        "amplitude": jnp.asarray(params.curves.amplitude).tolist(),
    }
    if isinstance(params.curves, SumOfGaussiansCurve):
        curve.update({
            "sigma_nm": jnp.asarray(params.curves.sigma / nm).tolist(),
            "centers_nm": jnp.asarray(params.curves.centers / nm).tolist(),
        })
    result = {
        "phase": phase,
        "step": step,
        "loss": loss,
        "curve_mode": CURVE_MODE,
        "spacings_mm": jnp.asarray(params.spacings / mm).tolist(),
        "curve": curve,
    }
    path = run_dir / f"best_{phase}.json"
    temporary_path = path.with_suffix(".json.tmp")
    temporary_path.write_text(json.dumps(result, indent=2) + "\n")
    temporary_path.replace(path)
    return path


def main():
    run_dir = RUNS_ROOT / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Run directory: {run_dir}")

    initial_params = _build_initial_params()
    params = initial_params
    state = adam_init(params)
    is_flat = CURVE_MODE == "flat"

    model_label = "flat reflectance" if is_flat else "RGB reflectance"
    var_detail = ("one flat reflectance per mirror" if is_flat
                  else "per-mirror per-band amplitude + sigma")
    print(f"── Perseus pupil optimization ({model_label}, spacings frozen) ──")
    print(f"Variables: {_num_design_vars(params)} ({var_detail})")
    window_mm_x = KERNEL_SIZE_CELLS * float(_CELL_PITCH_X) / mm
    window_mm_y = KERNEL_SIZE_CELLS * float(_CELL_PITCH_Y) / mm
    print(f"Mirrors:   {NUM_MIRRORS}, frozen spacing {float(SEED_SPACING)/mm:.2f} mm, "
          f"chassis {float(CHASSIS_Z)/mm:.2f} mm")
    print(f"Pupil window: {KERNEL_SIZE_CELLS}×{KERNEL_SIZE_CELLS} cells "
          f"({window_mm_x:.2f}×{window_mm_y:.2f} mm) — "
          f"sample grid {SAMPLE_NX}×{SAMPLE_NY}, eyebox grid {EYEBOX_NX}×{EYEBOX_NY}")
    print(f"Eyebox:    {2*EYEBOX_HALF_X/mm:.1f}×{2*EYEBOX_HALF_Y/mm:.1f} mm, "
          f"{EYEBOX_NX}×{EYEBOX_NY} cells")
    print(f"FOV:       ±{X_FOV/deg/2:.1f}° × ±{Y_FOV/deg/2:.1f}°, "
          f"{FOV_GRID.num_x}×{FOV_GRID.num_y} samples")
    print(f"Spectrum:  {SPECTRAL_SAMPLES} uniform samples, "
          f"{float(_w_lo)/nm:.0f}–{float(_w_hi)/nm:.0f} nm "
          "(target band; efficiency is normalized to in-band input)")
    if not is_flat:
        print("Shape target: projector W spectrum (preserve panel's D65 white)")
    print(f"I_in:      {INPUT_FLUX:.1f}  "
          f"(target_relative={merit_cfg_phase1.target_relative})")

    # Ceiling diagnostic — brightest achievable if every mirror pegs at max.
    ceiling_response = _compute_spectral_response(_ceiling_params(initial_params))
    ceiling_lum_per_angle = jnp.sum(
        ceiling_response * LUMINANCE_TRACE_WEIGHTS.reshape(1, 1, -1), axis=-1)
    ceiling_brightness = jnp.mean(ceiling_lum_per_angle, axis=-1) / INPUT_FLUX
    print(f"Ceiling per-cell brightness (reflectance=max): "
          f"min={float(ceiling_brightness.min()):.5f}  "
          f"mean={float(ceiling_brightness.mean()):.5f}  "
          f"max={float(ceiling_brightness.max()):.5f}  "
          f"(target={PER_CELL_TARGET})")

    initial_breakdown = breakdown_fn(params, merit_cfg_phase1)
    _print_breakdown("Initial merit (phase 1 weights)", initial_breakdown)

    loss_history = []
    best_phase1_loss = float(initial_breakdown["total"])
    best_phase1_step = 0
    best_phase1_params = params

    # The best design of each phase is kept in memory and written to
    # best_<phase>.json once, when the phase ends (not on every improvement).
    print("\n── Phase 1: target-focused (drive every cell to target) ──")
    for step in range(PHASE1_STEPS):
        loss, grad = value_and_grad_phase1(params)
        loss_value = float(loss)
        if loss_value < best_phase1_loss:
            best_phase1_loss = loss_value
            best_phase1_step = step
            best_phase1_params = params
        params, state = adam_step(params, _freeze_spacings(grad), state,
                                  adam_cfg_phase1)
        params = _clip(params)
        loss_history.append(loss_value)
        print(f"step {step+1:4d}/{PHASE1_STEPS}  loss={loss_value:.8f}")

    phase1_breakdown = breakdown_fn(params, merit_cfg_phase1)
    phase1_final_loss = float(phase1_breakdown["total"])
    if phase1_final_loss < best_phase1_loss:
        best_phase1_loss = phase1_final_loss
        best_phase1_step = PHASE1_STEPS
        best_phase1_params = params
    best_path = _save_best_result(
        run_dir, "phase1", best_phase1_step, best_phase1_loss, best_phase1_params)
    print(f"Phase 1 best score: {best_phase1_loss:.8f} at step {best_phase1_step} "
          f"→ {best_path}")
    # Continue and report from the best evaluated phase-1 design, not merely
    # Adam's final update (which may have stepped away from the minimum).
    params = best_phase1_params
    phase1_breakdown = breakdown_fn(params, merit_cfg_phase1)
    _print_breakdown("Best phase 1 result", phase1_breakdown)

    # Phase 2 (RGB only): polish spectrum-preservation. A flat mirror preserves
    # the panel spectrum by construction, so a shape phase has nothing to do.
    if is_flat:
        final_merit_cfg = merit_cfg_phase1
        final_breakdown = phase1_breakdown
    else:
        print("\n── Phase 2: target + spectrum-preserving shape ──")
        state = adam_init(params)
        best_phase2_loss = float("inf")
        best_phase2_step = 0
        best_phase2_params = params
        for step in range(PHASE2_STEPS):
            loss, grad = value_and_grad_phase2(params)
            loss_value = float(loss)
            if loss_value < best_phase2_loss:
                best_phase2_loss = loss_value
                best_phase2_step = step
                best_phase2_params = params
            params, state = adam_step(params, _freeze_spacings(grad), state,
                                      adam_cfg_phase2)
            params = _clip(params)
            loss_history.append(loss_value)
            print(f"step {step+1:4d}/{PHASE2_STEPS}  loss={loss_value:.8f}")
        final_merit_cfg = merit_cfg_phase2
        final_breakdown = breakdown_fn(params, final_merit_cfg)
        phase2_final_loss = float(final_breakdown["total"])
        if phase2_final_loss < best_phase2_loss:
            best_phase2_loss = phase2_final_loss
            best_phase2_step = PHASE2_STEPS
            best_phase2_params = params
        best_path = _save_best_result(
            run_dir, "phase2", best_phase2_step, best_phase2_loss, best_phase2_params)
        print(f"Phase 2 best score: {best_phase2_loss:.8f} at step {best_phase2_step} "
              f"→ {best_path}")
        params = best_phase2_params
        final_breakdown = breakdown_fn(params, final_merit_cfg)

    _print_breakdown("Final merit", final_breakdown)

    print("\nFrozen spacings (mm):",
          [f"{float(spacing)/mm:.3f}" for spacing in params.spacings])
    _print_final_curves(params)

    print("\n── Dense post-optimization validation ──")
    response = _compute_spectral_response_for(
        params, VALIDATION_PROJECTOR, VALIDATION_FOV_GRID.flat_directions,
        VALIDATION_WAVELENGTHS)
    validation_merit_cfg = PupilMeritConfig(
        target_relative=PER_CELL_TARGET,
        d65_weights=VALIDATION_SHAPE_TARGET,
        luminance_weights=VALIDATION_LUMINANCE_WEIGHTS,
        weight_target=final_merit_cfg.weight_target,
        weight_shape=final_merit_cfg.weight_shape,
        asymmetric_target=final_merit_cfg.asymmetric_target,
    )
    validation_breakdown = _with_ghost(
        merit_breakdown(response, VALIDATION_INPUT_FLUX, validation_merit_cfg,
                        cell_mask=CELL_MASK),
        params, VALIDATION_WAVELENGTHS, VALIDATION_LUMINANCE_WEIGHTS)
    _print_breakdown("Dense validation merit", validation_breakdown)

    luminance_per_angle = jnp.sum(
        response * VALIDATION_LUMINANCE_WEIGHTS.reshape(1, 1, -1), axis=-1)
    mean_luminance = jnp.mean(luminance_per_angle, axis=-1)             # (S,)
    relative_brightness = mean_luminance / VALIDATION_INPUT_FLUX

    grid = relative_brightness.reshape(EYEBOX_NY, EYEBOX_NX)
    print(f"\nEyebox brightness map (relative to input flux, target={PER_CELL_TARGET}):")
    for row in grid:
        print("  " + "  ".join(f"{float(v):.4f}" for v in row))
    print(f"min={float(relative_brightness.min()):.5f}  "
          f"max={float(relative_brightness.max()):.5f}  "
          f"std={float(relative_brightness.std()):.5f}")

    final_system = build_system(params, probe_wavelengths=VALIDATION_WAVELENGTHS)

    if is_flat:
        optimizer_config = {
            "algorithm": "adam",
            "steps": PHASE1_STEPS,
            "peak_lr": adam_cfg_phase1.peak_lr,
            "warmup_steps": adam_cfg_phase1.warmup_steps,
            "best_step": best_phase1_step,
            "best_loss": best_phase1_loss,
            "focus": "target (flat reflectance, fixed spacing)",
            "curve": "ConstantCurve (wavelength-flat)",
        }
    else:
        optimizer_config = {
            "algorithm": "adam_two_phase",
            "phase1": {"steps": PHASE1_STEPS, "peak_lr": adam_cfg_phase1.peak_lr,
                       "warmup_steps": adam_cfg_phase1.warmup_steps,
                       "best_step": best_phase1_step,
                       "best_loss": best_phase1_loss,
                       "focus": "target"},
            "phase2": {"steps": PHASE2_STEPS, "peak_lr": adam_cfg_phase2.peak_lr,
                       "warmup_steps": adam_cfg_phase2.warmup_steps,
                       "best_step": best_phase2_step,
                       "best_loss": best_phase2_loss,
                       "focus": "target+shape (spectrum-preserving)"},
            "schedule": "warmup_cosine_decay",
            "total_steps": PHASE1_STEPS + PHASE2_STEPS,
            "curve": "SumOfGaussiansCurve (5-band RGB)",
        }
    optimizer_config.update({
        "spectral_threshold": SPECTRAL_THRESHOLD,
        "spectral_samples": SPECTRAL_SAMPLES,
        "spectral_range_nm": [TARGET_WAVELENGTH_MIN_NM,
                              TARGET_WAVELENGTH_MAX_NM],
        "efficiency_normalization": "photometric input within target band",
        "num_mirrors": NUM_MIRRORS,
        "ghost_penalty": {
            "weight": GHOST_WEIGHT,
            "reference_reflectance": GHOST_CONFIG.reference_reflectance,
            "exponent": GHOST_CONFIG.exponent,
            "spectral_weights": "photopic luminance (trace wavelengths)",
        },
        "optimize_spacings": OPTIMIZE_SPACINGS,
        "curve_mode": CURVE_MODE,
        "geometry": (f"perseus (tilted {NUM_MIRRORS}-mirror, "
                     "build_parametrized_perseus)"),
        "validation": {
            "projector_nx": VALIDATION_PROJECTOR_NX,
            "projector_ny": VALIDATION_PROJECTOR_NY,
            "angular_steps_x": VALIDATION_ANGULAR_STEPS_X,
            "angular_steps_y": VALIDATION_ANGULAR_STEPS_Y,
            "spectral_samples": VALIDATION_SPECTRAL_SAMPLES,
            "spectral_range_nm": [TARGET_WAVELENGTH_MIN_NM,
                                  TARGET_WAVELENGTH_MAX_NM],
            "breakdown": {k: float(v) for k, v in validation_breakdown.items()},
        },
    })

    report_path = save_optimization_report(
        run_dir,
        system=final_system,
        projectors=[PROJECTOR],
        fov_grid=FOV_GRID,
        merit_config=final_merit_cfg,
        optimizer_config=optimizer_config,
        param_bounds=bounds,
        initial_params=initial_params,
        final_params=params,
        initial_breakdown={k: float(v) for k, v in initial_breakdown.items()},
        final_breakdown={k: float(v) for k, v in final_breakdown.items()},
        loss_history=loss_history,
        eyebox_config={
            "half_x": EYEBOX_HALF_X,
            "half_y": EYEBOX_HALF_Y,
            "nx": EYEBOX_NX,
            "ny": EYEBOX_NY,
        },
    )
    print(f"\nSaved optimization report: {report_path}")

    # Self-contained, reproducible description of the final system: units,
    # design parameters, resolved geometry with in-plane axes, glass n(λ),
    # projector, FOV and eyebox conventions, key distances.
    final_pupil = next(element for element in final_system.elements
                       if isinstance(element, RectangularPupil))
    system_snapshot_path = save_system_snapshot(
        run_dir,
        system=final_system,
        projector=PROJECTOR,
        fov_grid=FOV_GRID,
        eyebox={
            "center": final_pupil.position,
            "normal": final_pupil.normal,
            "half_x": EYEBOX_HALF_X,
            "half_y": EYEBOX_HALF_Y,
            "nx": EYEBOX_NX,
            "ny": EYEBOX_NY,
            "eye_pupil_window_cells": KERNEL_SIZE_CELLS,
        },
        design_parameters=perseus_design_parameters(
            glass_material=COMBINER_MATERIAL, num_mirrors=NUM_MIRRORS,
            chassis_z=CHASSIS_Z),
        builder="helios.perseus_params.build_parametrized_perseus "
                "(examples/optimize_pupil_perseus.py: build_system)",
    )
    print(f"Saved system snapshot: {system_snapshot_path}")

    # Cell-centered axes matching the merit grid convention.
    pupil_x_mm = jnp.linspace(
        -EYEBOX_HALF_X + _CELL_PITCH_X / 2,
        EYEBOX_HALF_X - _CELL_PITCH_X / 2,
        EYEBOX_NX,
    )
    pupil_y_mm = jnp.linspace(
        -EYEBOX_HALF_Y + _CELL_PITCH_Y / 2,
        EYEBOX_HALF_Y - _CELL_PITCH_Y / 2,
        EYEBOX_NY,
    )
    scan_cfg = ScanConfig(
        base_direction=PROJECTOR_DIRECTION,
        x_fov=float(X_FOV), y_fov=float(Y_FOV),
        num_x=VALIDATION_FOV_GRID.num_x, num_y=VALIDATION_FOV_GRID.num_y,
    )
    save_run(
        run_dir,
        final_system, VALIDATION_PROJECTOR, scan_cfg,
        response=response,
        pupil_x_mm=pupil_x_mm,
        pupil_y_mm=pupil_y_mm,
        scan_angles=VALIDATION_FOV_GRID.angles_grid,
        wavelengths_nm=VALIDATION_WAVELENGTHS / nm,
    )
    print(f"Saved run inputs + response to: {run_dir}")

    pupil_report_path = render_pupil_report(run_dir)
    print(f"Saved pupil report: {pupil_report_path}")
    coverage_report_path = write_eyebox_coverage_report(run_dir, params)
    print(f"Saved eyebox coverage report: {coverage_report_path}")


if __name__ == "__main__":
    main()
