"""Design physical thin-film coatings for the Perseus mirror stack with **Atlas**.

This is the bridge between the two projects. ``optimize_pupil_perseus.py``
produces, per mirror, a *target reflectance curve* ``R(λ)`` — the fraction of
light each partial mirror should pick off, per wavelength. That curve is an
abstract spec; it says nothing about how to build the mirror. **Atlas**
(``/PycharmProjects/Atlas``) is the thin-film designer that turns such a spec
into a real multilayer stack (materials + thicknesses) via differentiable TMM.

This example takes the output of ``optimize_pupil_perseus.py`` and, **for every
mirror in the stack**, hands Atlas everything it needs to find its coating:

- **target reflectance** ``R(λ)`` — read straight from the optimizer's saved
  report (each mirror element stores its reflectance sampled over wavelength);
- **angle(s) of incidence** — the beam refracts into the ophthalmic glass at the
  combiner's entry face, so the mirror is hit at an in-glass AOI; we sweep the
  FOV to get the angle *range* the coating must hold. All mirrors share one
  normal, so the AOI is common to the stack — only ``R(λ)`` differs per mirror;
- **projector spectrum** — the PlayNitride panel's emission, used to weight the
  fit toward the wavelengths that actually carry light;
- **substrate/medium** — the mirror is embedded in index-matched ophthalmic
  glass (``GLASS``, N-BASF2), so the coating sits glass-on-both-sides;
- **film materials** — the high/low-index pair comes from ``COATING_MATERIALS``,
  one of the :class:`CoatingMaterials` presets (``BALZERS``: fixed-dispersion
  Nb2O5/SiO2; ``PLD``: tunable TiO2/Al2O3 whose film indices are optimized too);
- **angular suppression** — besides matching ``R(λ)`` for s light at the
  display angles, each coating keeps unpolarized reflection low at
  ``SUPPRESSION_REGIONS`` (10–36° and 60–75° by default: the last and first
  reflections of the TIR ghosts traced in ``visualize_perseus_sun.py``), via an
  Atlas ``MultiTarget``. Suppression spans ``SUPPRESSION_BAND_NM`` (440–660 nm)
  weighted by sun × eye visibility (``SUPPRESSION_SPECTRAL_WEIGHTING``), so the
  merit sees the reflection as perceived; reports add perceived metrics and a
  perceived two-reflection sun ghost. Display Rp is not optimized, only reported.
  ``MONITORED_REGIONS`` are reported but not optimized (none by default).

The first mirror is designed in stages: basin hopping on the display alone,
then warm-started basin hopping through ``SUPPRESSION_WEIGHT_RAMP`` up to
``SUPPRESSION_WEIGHT``, then a robust L-BFGS polish under the manufacturer's
per-layer thickness tolerance. With ``WARM_START_FROM_PREVIOUS`` every later mirror starts from the
previous mirror's design and runs only the final-weight stage and the polish
(``examples/sweep_coating_film_count.py`` sweeps ``NUM_SEED_FILMS`` on one
mirror). Each design then gets:

- an **angular report** — R(λ, θ) over 0–85° for s, p and unpolarized light,
  display Rs per LED color, worst / mean reflectance per suppression region
  (and where it sits), the two-reflection ghost product, and the unconstrained
  angles below the first region; printed, saved in the JSON, and plotted;
- a **tolerance analysis** — scrambled-Sobol Monte Carlo of bounded per-layer
  thickness (manufacturer's ± limit) and Gaussian index errors, scoring display Rs (yield, judged on
  the wavelengths ``TOLERANCE_SPEC_WAVELENGTHS`` selects; projector-weighted
  RMS) and the worst suppressed reflectance (percentiles).

The whole run is written to a single consolidated JSON holding the **system +
mirror state**, the **design parameters**, and the **per-mirror results**
(coating recipes, deposition order, achieved R, angular report, tolerance), plus
one interactive HTML per mirror (display fit, angular map, angular profile).

Prerequisite: run ``optimize_pupil_perseus.py`` first (this reads its latest
report). ``atlas`` must be importable — added as an editable path dependency
(``uv add --editable ../Atlas``).

Run::

    python examples/design_perseus_mirror_coating.py
"""

# Atlas must precede JAX here, so this intentionally differs from isort order.
# ruff: noqa: I001
import copy
import hashlib
import json
import multiprocessing
import os
import resource
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace

# Import atlas BEFORE jax so its XLA multi-core flag takes effect (see
# atlas/__init__.py). apollo14 (which imports jax) is imported after.
from atlas import (
    Layer, Material, Materials, MultiTarget, OpticalDesigner, Target, example_output_dir,
)
from atlas.core.merit import ParamLayout, compute_robust_merit, generate_perturbations
from atlas.core.stack import Stack
from atlas.core.tmm import _precompute_fixed_nk_data, compute_rt_polarized, get_jit_merit
from atlas.optimizers.basin_hopping import BasinHoppingOptimizer
from atlas.optimizers.lbfgs import LBFGSOptimizer
import jax
import jax.numpy as jnp
import numpy as np
import plotly.graph_objects as go
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots
import scipy.optimize
from scipy.stats import norm, qmc

from apollo14.geometry import snell_refract
from apollo14.materials import air, refractive_index
from apollo14.perseus import (
    PERSEUS_BEAM_HEIGHT,
    PERSEUS_BEAM_WIDTH,
    PERSEUS_FOV_AROUND_PROJECTOR_Y,
    PERSEUS_FOV_AROUND_X,
    PERSEUS_LIGHT_POSITION,
    PERSEUS_PROJECTOR_DIRECTION,
    build_perseus_geometry,
    spacings_for_count,
)
from apollo14.projector import FovGrid, PlayNitrideLed
from apollo14.units import mm, nm
from helios.ghost_merit import sun_ghost_visibility_np
from helios.merit import _D65_TABLE_NM, _D65_TABLE_SPD
from helios.photometry import cie1931_xyz_np

# ── Which optimizer output, which mirrors ───────────────────────────────────
# REPORT_DIR = None → auto-pick the newest optimize_pupil_perseus run.
# MIRROR_INDICES = None → design every mirror in the stack; or a list for a subset.
OPTIMIZE_RUNS_ROOT = Path("examples/reports/optimize_pupil_perseus")
REPORT_DIR: Path | None = None
MIRROR_INDICES: list[int] | None = None

# ── Coating design knobs (fed to Atlas) ─────────────────────────────────────
REFERENCE_WAVELENGTH_NM = 550.0     # glass index / QWOT seed reference
POLARIZATION = "s"                  # 100% s input; incident p power is zero
NUM_WAVELENGTHS = 120               # target sample points across the band
NUM_ANGLES = 5                      # AOI samples across the swept range

# Alternating high/low-index films (DBR-style contrast) in GLASS. These are
# the optimized films; BONDING_FILM (if any) comes on top of them.
# NUM_SEED_FILMS = 11                 # 11 films hold the display fit AND the suppression
# 17 (+ bonding film = 18 layers): 2026-12-28 study, 8 mirrors × 13–21 films ×
# 7 seeds — lowest seen sun ghost on average (median 0.093% vs 0.116–0.131%);
# per-mirror optima were within seed scatter, so one count for all mirrors.
NUM_SEED_FILMS = 17
THICKNESS_BOUNDS_NM = (15.0, 200.0)
# Fixed-thickness film the design light meets first (layers[0]; deposited
# last). Optowide contact-bonds the wafers (no glue) onto this SiO2. It is
# not optimized, but the tolerance Monte Carlo perturbs it like every film.
# Above SiO2's ~62° critical angle in BASF2 it is a thin frustrated-TIR
# barrier: on mirror 3 it raised the 60–75° mean R from ~4% to ~6% and the
# seen sun ghost by ~35–40% (2026-12-28 study).
# None → no bonding film.
BONDING_FILM = dict(material_path="optowide.SiO2", thickness_nm=15.0)


# ── Coating materials (switch with COATING_MATERIALS below) ─────────────────

@dataclass(frozen=True)
class CoatingMaterials:
    """The high/low-index film pair of the seed stack, plus its index settings.

    Materials are named by their Atlas catalog path (``"balzers.Nb2O5"``) and
    resolved on first use, so a configuration whose data files are missing
    does not break the script while another configuration is selected.

    Fixed-dispersion pairs need only the two names. Tunable pairs (PLD) also
    need, per film type, a ``seed_index`` and ``index_bounds`` — the design
    variable is the film's index at the *material's own* reference wavelength
    (Atlas ``n_param``) — and an ``index_tolerance`` (Gaussian 1σ) used by the
    robust polish and the Monte Carlo. The bounds must lie inside the measured
    recipe range: outside it Atlas clamps the index, its gradient is zero and
    the optimizer cannot move it.

    The manufacturer's per-layer thickness tolerance is a hard ± limit, set by
    exactly one of ``thickness_tolerance_nm`` (absolute, the same for every
    film) or ``thickness_tolerance_fraction`` (relative to each film's nominal
    thickness). The robust polish uses ``limit / ATLAS_TOLERANCE_SIGMA_DIVISOR``
    as its Gaussian 1σ; the Monte Carlo draws uniformly within ±limit.
    """
    name: str
    high_index_material_path: str
    low_index_material_path: str
    high_seed_index: float | None = None
    low_seed_index: float | None = None
    high_index_bounds: tuple[float, float] | None = None
    low_index_bounds: tuple[float, float] | None = None
    index_tolerance: float = 0.005
    thickness_tolerance_nm: float | None = None
    thickness_tolerance_fraction: float | None = None

    def thickness_limit_nm(self, thickness_nm: float) -> float:
        """Hard ± thickness limit (nm) of a film with this nominal thickness."""
        if self.thickness_tolerance_nm is not None:
            return float(self.thickness_tolerance_nm)
        return float(thickness_nm) * float(self.thickness_tolerance_fraction)

    def describe_thickness_tolerance(self) -> str:
        if self.thickness_tolerance_nm is not None:
            return f"±{self.thickness_tolerance_nm:g} nm per layer"
        return f"±{100 * self.thickness_tolerance_fraction:g}% of each layer"

    @staticmethod
    def _resolve(path: str) -> Material:
        material = Materials
        for attribute in path.split("."):
            material = getattr(material, attribute)
        return material

    @property
    def high_index_material(self) -> Material:
        return self._resolve(self.high_index_material_path)

    @property
    def low_index_material(self) -> Material:
        return self._resolve(self.low_index_material_path)

    @property
    def is_tunable(self) -> bool:
        return self.high_index_material.is_tunable or self.low_index_material.is_tunable

    def film_options(self, is_high: bool) -> dict:
        """Extra ``Layer`` keyword arguments for a high (or low) index film."""
        material = self.high_index_material if is_high else self.low_index_material
        if not material.is_tunable:
            return {}
        return dict(
            refractive_index=self.high_seed_index if is_high else self.low_seed_index,
            vary_n=True,
            n_bounds=self.high_index_bounds if is_high else self.low_index_bounds,
            n_tolerance=self.index_tolerance,
        )

    def seed_index_at(self, is_high: bool, wavelength_nm: float) -> float:
        """Real index of the seed film at ``wavelength_nm``."""
        material = self.high_index_material if is_high else self.low_index_material
        seed_index = self.high_seed_index if is_high else self.low_seed_index
        layer_options = {"refractive_index": seed_index} if material.is_tunable else {}
        return float(Layer(material=material, thickness=1.0, **layer_options)
                     .index_at(wavelength_nm).real)

    def validate(self) -> None:
        """Check the thickness tolerance, and tunable seeds/bounds against the recipes."""
        if (self.thickness_tolerance_nm is None) == (self.thickness_tolerance_fraction is None):
            raise ValueError(f"{self.name}: set exactly one of thickness_tolerance_nm or "
                             "thickness_tolerance_fraction")
        tolerance = (self.thickness_tolerance_nm if self.thickness_tolerance_nm is not None
                     else self.thickness_tolerance_fraction)
        if not tolerance > 0:
            raise ValueError(f"{self.name}: thickness tolerance must be positive, got {tolerance}")
        for is_high, label in ((True, "high"), (False, "low")):
            material = self.high_index_material if is_high else self.low_index_material
            if not material.is_tunable:
                continue
            seed_index = self.high_seed_index if is_high else self.low_seed_index
            index_bounds = self.high_index_bounds if is_high else self.low_index_bounds
            if seed_index is None or index_bounds is None:
                raise ValueError(f"{self.name}: tunable {label}-index film {material.name} "
                                 "needs a seed index and index bounds")
            recipe_low, recipe_high = material.n_range
            lower_bound, upper_bound = index_bounds
            if not recipe_low <= lower_bound < upper_bound <= recipe_high:
                raise ValueError(
                    f"{self.name}: {label}-index bounds {index_bounds} must lie inside the "
                    f"measured recipe range of {material.name} "
                    f"({recipe_low:.4f}–{recipe_high:.4f})")
            if not lower_bound <= seed_index <= upper_bound:
                raise ValueError(f"{self.name}: {label}-index seed {seed_index} is outside "
                                 f"its bounds {index_bounds}")

    def describe(self) -> dict:
        """JSON-ready summary of the configuration."""
        return {
            "config": self.name,
            "tunable": self.is_tunable,
            "high_index_material_path": self.high_index_material_path,
            "low_index_material_path": self.low_index_material_path,
            "high_seed_index": self.high_seed_index,
            "low_seed_index": self.low_seed_index,
            "high_index_bounds": (list(self.high_index_bounds)
                                  if self.high_index_bounds else None),
            "low_index_bounds": (list(self.low_index_bounds)
                                 if self.low_index_bounds else None),
            "index_tolerance": self.index_tolerance,
            "thickness_tolerance_nm": self.thickness_tolerance_nm,
            "thickness_tolerance_fraction": self.thickness_tolerance_fraction,
            "thickness_tolerance": self.describe_thickness_tolerance(),
        }


# Per-manufacturer thickness tolerances (hard ± per layer):
#   Optowide — ±1 nm on every layer (vendor spec, 2026-12-22);
#   Balzers, PLD — no vendor figure yet: ±1% of each layer (the former default).

# Fixed-dispersion Balzers films: thickness is the only design variable, and
# the index is not perturbed by the robust polish or the Monte Carlo.
BALZERS = CoatingMaterials(
    name="balzers",
    high_index_material_path="balzers.Nb2O5",
    low_index_material_path="balzers.SiO2",     # or "balzers.Al2O3"
    thickness_tolerance_fraction=0.01,
)

# Fixed-dispersion Balzers Nb2O5/Al2O3. SiO2 (n ≈ 1.47) in BASF2 glass
# (n ≈ 1.67) is above its critical angle from ~62° up, so every SiO2 film
# becomes a frustrated-TIR barrier across the 60–75° ghost band. Al2O3
# (n ≈ 1.65) keeps propagating up to ~81°, at the cost of lower contrast
# against Nb2O5 (more films for the same display fit).
BALZERS_AL2O3 = CoatingMaterials(
    name="balzers_al2o3",
    high_index_material_path="balzers.Nb2O5",
    low_index_material_path="balzers.Al2O3",
    thickness_tolerance_fraction=0.01,
)

OPTOWIDE = CoatingMaterials(
    name="optowide",
    high_index_material_path="optowide.Nb2O5",
    low_index_material_path="optowide.SiO2",
    thickness_tolerance_nm=1.0,
)

OPTOWIDE_AL2O3 = CoatingMaterials(
    name="optowide",
    high_index_material_path="optowide.Nb2O5",
    low_index_material_path="optowide.Al2O3",
    thickness_tolerance_nm=1.0,
)

# Tunable PLD films (LAM recipes): each film's index is a design variable.
# - TiO2's index is its value at 550 nm. Measured recipes: 1.761, 2.395, 2.527,
#   2.580. Above 2.527 the interpolation picks up the absorbing 2.580 recipe
#   (k ≈ 0.03 at 448 nm already at n = 2.54), so the upper bound keeps ~5σ of
#   index tolerance below it; below 2.40 there is no measured recipe.
# - Al2O3's index is its value at 600 nm (not 550). Recipes span 1.4714–1.6746.
PLD = CoatingMaterials(
    name="pld",
    high_index_material_path="pld.TiO2",
    low_index_material_path="pld.Al2O3",
    high_seed_index=2.45,
    low_seed_index=1.50,
    high_index_bounds=(2.40, 2.50),
    low_index_bounds=(1.48, 1.66),
    index_tolerance=0.005,
    thickness_tolerance_fraction=0.01,
)

# COATING_MATERIALS = PLD         # ← switch to PLD for the tunable stack
# COATING_MATERIALS = OPTOWIDE    # Nb2O5/SiO2: SiO2 TIR caps 60–75° at ~17–23%
COATING_MATERIALS = OPTOWIDE_AL2O3   # no SiO2 TIR in the 60–75° band

# The targets are weak (~2%) partial mirrors, so the seed must start in a
# low-reflectance basin. A QWOT H/L stack is a high reflector (seed Rs up to
# ~98%) and L-BFGS gets trapped near it (merit ~1e-2). Instead, seed the high-
# index films thin (at the lower bound) and the low-index spacers at QWOT
# computed from the low-index material's real index.
SEED_THICKNESS_HIGH_NM = THICKNESS_BOUNDS_NM[0]
# Manufacturing thickness (height) tolerance: a hard ± limit per layer, set
# per manufacturer on COATING_MATERIALS (thickness_tolerance_nm / _fraction).
# Atlas expresses tolerances as Gaussian 1σ values, so its robust optimizer
# uses limit / ATLAS_TOLERANCE_SIGMA_DIVISOR.
ATLAS_TOLERANCE_SIGMA_DIVISOR = 3.0
# The index 1σ lives on COATING_MATERIALS.index_tolerance — it only applies to
# tunable-index films. Fixed-dispersion films (Balzers/MoveOn) are not perturbed
# in index by the robust optimizer or the Monte Carlo.
# Robust polish samples. The ±1% thickness tolerance moves the merit by only
# ~1% (2026-11-15 run: polish ended ~1% above the nominal basin merit on every
# mirror), so 16 samples suffice; the Monte Carlo below checks robustness.
ROBUST_OPTIMIZATION_SAMPLES = 32
TOLERANCE_VALIDATION_SAMPLES = 1024
TOLERANCE_VALIDATION_BATCH_SIZE = 64
# Display spec — what "yield" counts and what the yield term optimizes. Per
# mirror, at every design angle, the panel light it reflects must keep
#   luminance  within ±TOLERANCE_MAX_LUMINANCE_ERROR (relative) of the target's, and
#   white point within Δxy ≤ TOLERANCE_MAX_DELTA_XY of the target's (CIE 1931).
# Derived 2026-12-28 from the eyebox requirement "≥ 50% of peak brightness;
# D65 distance as today's designs":
#   luminance — with random per-mirror brightness errors (8 wafers, ideal
#     eyebox of 2026-12-22), ±10% keeps the ≥50%-of-peak eyebox within 0.4 pp
#     (median) / 2.4 pp (95th percentile) of the ideal's coverage (±15%:
#     1.0 / 4.6 pp; alternating ±15%: 19.5 pp);
#   color — the coating's spectral features shift with angle (blue rises and
#     red falls across the AOI range, ±12% per band on the 2026-12-28 designs)
#     and ±1 nm films spread it further: today's builds shift each mirror's
#     white by Δxy 0.03–0.04 (median) / 0.05–0.07 (95th percentile), i.e. the
#     ~0.045 from ideal seen at the eyebox. 0.05 ≈ their 90th percentile, so
#     color may not get worse than today but is not pushed below it.
# A ±10% per-LED-band spec was tried first: it failed on that accepted color
# tilt (yield ~1%) although luminance passed in 27–62% of builds.
TOLERANCE_MAX_LUMINANCE_ERROR = 0.10
TOLERANCE_MAX_DELTA_XY = 0.05
# The former spec — worst single |Rs − target| ≤ 1 pp — is still reported
# ("max |Rs − target|" yield) but no longer drives yield or the optimization.
TOLERANCE_MAX_RS_ERROR = 0.01
# Where the max |Rs − target| figure (TOLERANCE_MAX_RS_ERROR) is judged:
#   "emission" — only display samples where the panel emits ≥ EMISSION_THRESHOLD
#                of peak (the band margins are fitted but not judged: an error
#                where almost no light is emitted is invisible);
#   "all"      — every display sample, margins included (the old behavior).
# The projector-weighted RMS error is reported either way. The visible effect
# on the eyebox (brightness/color) comes from examples/analyze_perseus_coating.py.
TOLERANCE_SPEC_WAVELENGTHS = "emission"
TOLERANCE_RANDOM_SEED = 42

# Optimizer budget PER MIRROR. BH_MAX_ITERATIONS is the display-only stage.
BH_MAX_ITERATIONS = 120
# Convergence tolerance (scipy L-BFGS-B ``ftol``) of every local search inside
# basin hopping. scipy stops when Δmerit / max(|merit|, 1) ≤ ftol; our merits
# are ~1e-5–1e-3, so the denominator is 1 and ftol acts as an ABSOLUTE Δmerit.
# Atlas's default 1e-8 is then ~0.01% of the merit per iteration and stops
# searches part-way down shallow valleys, so basin hopping compares unfinished
# local minima (mirror 0, 2026-11-26: full pipeline 8.0e-4 at 1e-8 vs 3.2e-4
# at 1e-12, worst 10–36° R 20% → 5%; ~2× the wall time). At 1e-12 searches run
# until the float32 merit stops registering improvement.
BH_LOCAL_TOL = 1e-12
# Iteration cap per local search. With BH_LOCAL_TOL = 1e-12 searches need up to
# ~210 iterations (Balzers) and ~310 (PLD with tunable index), 2026-11-26 probe.
# A run cut off before converging makes scipy reject the hop and discard its
# design, so keep this well above that range.
BH_LOCAL_MAXITER = 1000
# Hop size in normalized [0, 1] thickness space. 0.2 explores widely, which
# suits the display-only search (best 4.2e-5 vs 7.2e-5 at 0.05); once the
# suppression terms are on, small steps refine the found basin instead of
# jumping out of it (best 5.2e-4 at 0.05 vs 1.0e-3 at 0.2). Mirror 4, 2026-11-16.
BH_STEPSIZE = 0.2                   # display-only stage
RAMP_STEPSIZE = 0.05                # suppression ramp + final-weight stages
# Metropolis temperature: a worse hop is accepted with probability
# exp(-Δmerit / T). Merits here are ~1e-5 (display only) to ~3e-4 (with
# suppression), so T must sit near that scale to be selective; at T = 0.01
# exp(-Δ/T) ≈ 1 and every hop was accepted (a random walk, 2026-11-16).
BH_TEMPERATURE = 1e-5
POLISH_MAX_ITERATIONS = 100
# Basin hopping is seeded (Atlas default 42), so identical settings give an
# identical design; change BH_SEED to walk a different hop sequence.
BH_SEED = 17

# ── Multi-start search (fresh-start mirrors only) ───────────────────────────
# One seeded run samples a single path through the design space; 23 films
# losing to 19 (2026-12-17 sweep) shows the search, not physics, can limit the
# result. With MULTI_START_COUNT > 1 a fresh mirror is designed by "screen,
# then refine":
#   screen — MULTI_START_COUNT short searches (SCREEN_DISPLAY_HOPS display-only
#            hops, SCREEN_RAMP_HOPS per suppression stage, no polish), each
#            with its own hop seed (BH_SEED + start). Start 0 uses the standard
#            seed stack; the others draw random film thicknesses (high-index in
#            RANDOM_SEED_HIGH_NM, low-index in RANDOM_SEED_LOW_NM);
#   refine — the MULTI_START_REFINE best screened designs (by final-weight
#            merit) get REFINE_HOPS more final-weight hops and the robust
#            polish; the lowest robust merit is kept.
# The spread of the screened merits tells whether more search is worth it.
# Warm-started mirrors (WARM_START_FROM_PREVIOUS) are not multi-started.
MULTI_START_COUNT = 5                # 1 = off (single standard start)
MULTI_START_REFINE = 3
SCREEN_DISPLAY_HOPS = 15
SCREEN_RAMP_HOPS = 2
REFINE_HOPS = 16
# High-index films stay thin-ish so random starts begin in a weak-mirror basin
# (a thick Nb2O5 stack starts near a high reflector, see SEED_THICKNESS_HIGH_NM).
RANDOM_SEED_HIGH_NM = (15.0, 80.0)
RANDOM_SEED_LOW_NM = (15.0, 200.0)

# ── Warm start between mirrors ──────────────────────────────────────────────
# The per-mirror targets are close (flat 5.4–9.1%, rising down the stack) and
# independent runs kept rediscovering the same stack (2026-12-17: mirrors 4, 6
# and 7 converged to one design), while mirror 1 fell into a worse basin. With
# a warm start, each mirror after the first starts from the previous mirror's
# final design (in MIRROR_INDICES order) and runs only the final-weight stage
# for WARM_START_HOPS small hops, then the robust polish — skipping the
# display-only search and the ramp. WARM_START_COMPARE_FRESH additionally runs
# the full fresh pipeline per mirror and keeps whichever robust merit is lower
# (guards against chaining a mediocre basin, at ~2× the run time).
WARM_START_FROM_PREVIOUS = True
WARM_START_HOPS = 16
WARM_START_COMPARE_FRESH = False
# ── Seed loop (independent per mirror; replaces multi-start and warm start) ──
# With SEED_LOOP_COUNT > 1 every mirror is designed on its own by
# SEED_LOOP_COUNT independent starts, run in parallel processes:
#   start 0     — the best previous design of this mirror (PREVIOUS_DESIGN_JSON),
#                 refined by WARM_START_HOPS final-weight hops; the standard
#                 seed stack if that file has no design with this film layout;
#   start 1…N−1 — the full fresh pipeline from random film thicknesses, with
#                 hop seed BH_SEED + start.
# Every start then gets the yield polish below, and the start with the lowest
# yield-aware score wins. The 2026-12-28 seed study (8 mirrors × 7 seeds) found
# ~31% of random starts fall into a high-reflector basin (seen ghost 5–15%)
# and a ×1.5–2 spread among the rest, hence many starts.
SEED_LOOP_COUNT = 40                 # ≤ 1 → the multi-start / warm-start flow above
# coating_design.json-style file whose mirrors[].result.layers seed start 0.
PREVIOUS_DESIGN_JSON = "examples/reports/coating_seed_study/2026-12-28_best_17_films.json"
# Worker processes, one pinned core each (designs are single-core jobs; one
# multi-threaded JAX process per core oversubscribes the CPU). None → all
# cores but two, capped so SEED_LOOP_WORKER_MEMORY_GB fits in the available
# RAM: on 2026-12-28 62 workers on a 123 GB VM were OOM-killed after 2 h
# (one worker had grown to 3.2 GB). Every start runs in a fresh process, so
# compiled kernels do not pile up from one start to the next.
SEED_LOOP_WORKERS = None
SEED_LOOP_WORKER_MEMORY_GB = 3.0
# Every finished start is saved here (one JSON per mirror/start, in a folder
# named by a fingerprint of the settings), so a crashed or stopped run resumes
# where it left off: rerun the script with the same settings. Delete the
# folder to force a fresh run (code changes are not part of the fingerprint).
SEED_LOOP_CHECKPOINT_ROOT = "examples/reports/coating_seed_loop_checkpoints"

# ── Yield term (manufacturing yield inside the cost function) ───────────────
# Yield itself (fraction of builds with max |Rs − target| ≤ the spec limit) is
# a step function with no useful gradient, so the merit carries a continuous
# stand-in: the expected spec violation,
#     yield term = mean over simulated builds of  w·softplus((e_k − limit) / w),
# e_k = a build's worst |Rs − target| on the display spec wavelengths and
# angles, w = YIELD_HINGE_WIDTH. Failing builds add their excess (gradient
# never vanishes, even when every build fails); passing builds add ~0. Builds
# are uniform within the manufacturer's ± thickness limit (Sobol, seed
# YIELD_RANDOM_SEED + mirror, independent of the validation Monte Carlo).
#   YIELD_IN_SEARCH — the final-weight basin-hopping stage (and the warm-start
#                     stage) minimizes nominal merit + YIELD_WEIGHT · term with
#                     YIELD_SEARCH_SAMPLES builds; earlier stages stay nominal,
#                     since the display is not fitted yet there;
#   YIELD_POLISH    — after the robust polish, L-BFGS-B on robust merit +
#                     YIELD_WEIGHT · term with YIELD_SAMPLES builds.
# That polish objective ("score") also picks the seed-loop winner (it is
# computed even when YIELD_POLISH is off). The term is in spec units:
# a build's violation is max(|luminance error| / TOLERANCE_MAX_LUMINANCE_ERROR,
# Δxy / TOLERANCE_MAX_DELTA_XY) over the design angles (≤ 1 passes), and the
# term is the mean excess over 1 (0.5 = builds overshoot the spec by half of
# it on average). Under the former 1 pp spec the 2026-12-28 calibration on
# mirror 3 gave (weight, yield, seen ghost): 0 → 0.6%, 0.058%; 2e-3 → 5.7%,
# 0.076%; 5e-3 → 8.2%, 0.087%; 1.5e-2 → 9.3%, 0.097%, and ghost matters more
# than yield, so 2e-3 (≈ 25% of the merit at a typical excess) was kept;
# 2e-5 is its counterpart here (typical excess ~0.5). Not yet calibrated.
YIELD_IN_SEARCH = True
YIELD_POLISH = True
YIELD_WEIGHT = 2e-5
YIELD_HINGE_WIDTH = 0.1              # in spec units (1 = at the limit): rounds the hinge
YIELD_SEARCH_SAMPLES = 32
YIELD_SAMPLES = 128
YIELD_POLISH_MAX_ITERATIONS = 100
YIELD_RANDOM_SEED = 4242

# ── Angular suppression (ghosts / see-through) ──────────────────────────────
# Each mirror is a MultiTarget design:
#   display Rs  — match the optimizer's R(λ) for s light at the display AOI band;
#   suppression — unpolarized R as low as possible at SUPPRESSION_REGIONS.
# Display Rp is not a target (it is still reported in the angular summary).
# The regions come from the sun-ray ghost trace (visualize_perseus_sun.py):
# ghosts that TIR off a chassis face reach the eye via a last mirror reflection
# at ~25–36° after a first one at ~66–73°. The angles between them and the
# display band are unconstrained guard bands.
DISPLAY_WAVELENGTHS = "led_bands"   # "led_bands" (emission bands only) | "full" (420–680)
EMISSION_THRESHOLD = 0.10           # led_bands: radiance ≥ this fraction of peak…
# …widened by this margin (covers LED shifts with temperature/drive/binning).
# 10 nm reached 426/659 nm where the panel emits ~2.5% of peak, and those
# samples carried the worst display errors (2026-12-17 run); 5 nm drops them.
BAND_MARGIN_NM = 5.0
DISPLAY_STEP_NM = 3                 # …sampled every this many nm
SUPPRESSION_REGIONS = [
    dict(name="suppress 10-36°", angles_deg=(10.0, 36.0), num_angles=14),
    dict(name="suppress 60-75°", angles_deg=(60.0, 75.0), num_angles=16),
]
# A region may set "polarization": "s" | "p" | "both" (default "both" =
# unpolarized, right for sunlight ghosts). It only changes what is optimized;
# the angular report and tolerance Monte Carlo always score unpolarized R.
# Regions that are measured in the angular report (and its ghost product) but
# NOT optimized. Move an entry here from SUPPRESSION_REGIONS to leave it free.
MONITORED_REGIONS = []
SUPPRESSION_NUM_WAVELENGTHS = 40
SUPPRESSION_AGGREGATE = "soft_max"  # a ghost is as visible as its worst angle
# Spectrum of the suppression targets. The ghosts are sunlight seen by a
# daylight-adapted eye, so what matters is sun × eye (D65·V(λ),
# helios.ghost_merit.sun_ghost_visibility_np): 99% of the visible ghost lies in
# 448–665 nm and 420 nm is ~270× less visible than 550 nm, yet the worst
# reflections kept landing at 420–446 nm (2026-12-17/20 runs).
#   SUPPRESSION_BAND_NM — wavelengths suppressed. Keep the full 420–680 nm:
#       with a narrower 440–660 nm band (2026-12-22 09:13 run) the optimizer
#       parked reflection on the unconstrained edges — up to 80% at 420–435 nm
#       (10–36°) and 40% at 660–680 nm (60–75°);
#   SUPPRESSION_SPECTRAL_WEIGHTING — "sun_eye": the merit sees visibility·R,
#       the *perceived* reflection, so it works hardest where the ghost is
#       visible; "flat": every wavelength counts equally (the old behavior).
SUPPRESSION_BAND_NM = (420.0, 680.0)
SUPPRESSION_SPECTRAL_WEIGHTING = "sun_eye"   # "sun_eye" | "flat"
# Floor on the sun_eye visibility the optimizer sees: v_eff = floor +
# (1 − floor)·v, so no wavelength counts less than `floor` of the peak and an
# edge reflection of R costs like floor·R at 550 nm. Pure luminance weighting
# (floor 0) gives the edges weight ~1e-26 under the soft max. At 0.1 the
# 09:13 run still made the cheap blue end reflect (9–17% at 440–480 nm) where
# both ghost reflections overlap: a 28–48% dimmer but saturated violet ghost
# (xy ≈ 0.19, 0.09 vs sunlight 0.314, 0.335) — color is not in V(λ), and
# saturated blue looks brighter than its luminance (Helmholtz–Kohlrausch).
# 0.25 keeps the edges at a quarter of peak cost. Perceived metrics in the
# reports always use the true visibility (no floor); the report's ghost color
# (perceived_ghost xy / Δxy) shows whether the ghost stays neutral.
SUPPRESSION_VISIBILITY_FLOOR = 0.25
# Report flag: a ghost whose chromaticity is more than this (CIE xy distance)
# from sunlight's is marked "colored". For scale (2026-12-22 runs): flat
# weighting gave Δxy 0.03–0.065 (near-white, slightly green); sun_eye with a
# 440–660 nm band and floor 0.1 gave 0.26–0.28 (saturated violet).
GHOST_COLOR_WARN_DELTA_XY = 0.1
# An unsuppressed region's loss (~R² ≈ 0.25) dwarfs the display loss (~5e-5),
# so the weight is small; 1e-2 was chosen from the 2026-11-10 log sweep (best
# 10–36° suppression and lowest ghost product, display Rs still ≈ target).
SUPPRESSION_WEIGHT = 1e-2
# Continuation: fit the display alone first, then raise the suppression weight
# through these steps (warm-started, RAMP_HOPS hops each) up to the final one.
SUPPRESSION_WEIGHT_RAMP = (1e-4, 3e-4, 1e-3, 3e-3)
RAMP_HOPS = 8
# Robust basin hopping with the multi-target merit is very slow (hours per
# mirror); the global search runs nominal and the L-BFGS polish runs robust.
ROBUST_BASIN_HOPPING = False
# Print every basin-hopping hop and every suppression stage while a mirror is
# optimized. Off: each mirror prints only its best score once it is done.
VERBOSE_OPTIMIZATION = False
# One detailed line per L-BFGS-B run — every basin-hopping local search and the
# robust polish: iterations used, function evaluations, start → end merit,
# projected-gradient norm, layers pinned at a thickness bound, wall time, why
# it stopped, and (for basin hops) whether the hop was accepted.
LBFGS_PROGRESS = True
# >0: additionally print every N-th iteration inside each L-BFGS-B run.
LBFGS_PRINT_EVERY = 0

# Per-mirror angular report: R(λ, θ) for s, p and unpolarized on this grid.
ANGULAR_WAVELENGTHS_NM = np.linspace(420.0, 680.0, 131)
ANGULAR_ANGLES_DEG = np.arange(0.0, 85.5, 1.0)
SAVE_ANGULAR_MAPS = True            # store the maps in coating_design.json
# Validated categorical slots (light surface): Rs, Rp, unpolarized.
SERIES_COLORS = {"s": "#2a78d6", "p": "#eb6834", "unpolarized": "#1baf7a"}
SERIES_NAMES = {"s": "Rs", "p": "Rp", "unpolarized": "R unpolarized"}

SAVE_PER_MIRROR_PLOTS = True
OUTPUT_ROOT = "examples/reports"
# GLASS = Materials.moveon.MR10
GLASS = Materials.schott.BASF2

# ── Load the optimizer output ────────────────────────────────────────────────

def _latest_report_dir() -> Path:
    reports = sorted(OPTIMIZE_RUNS_ROOT.glob("*/optimization_report.json"))
    if not reports:
        raise FileNotFoundError(
            f"No optimization_report.json under {OPTIMIZE_RUNS_ROOT}. "
            f"Run examples/optimize_pupil_perseus.py first.")
    return reports[-1].parent


def load_report(report_dir: Path):
    """Return (mirrors, num_mirrors, curve_mode, size_wh_mm, mirror_normal,
    source_optimizer) parsed from an optimize_pupil_perseus report.

    ``mirrors`` is a list of ``(index, wavelengths_nm, reflectance)`` — one per
    PartialMirror. Size and normal are common to the stack (all mirrors share
    the same geometry), so they are returned once from the first mirror.
    """
    report = json.loads((report_dir / "optimization_report.json").read_text())
    elements = [e for e in report["system"]["elements"]
                if e["type"] == "PartialMirror"]
    if not elements:
        raise ValueError(f"No PartialMirror elements in {report_dir}")
    elements.sort(key=lambda e: int(e["name"].split("_")[1]))

    mirrors = []
    for mirror_index, element in enumerate(elements):
        element_index = int(element["name"].split("_")[1])
        if element_index != mirror_index:
            raise ValueError(
                f"Mirror indices must be contiguous from zero; found {element['name']}")
        wavelengths_nm = np.asarray(element["wavelengths"]) / float(nm)
        reflectance = np.asarray(element["reflectance"])
        if wavelengths_nm.shape != reflectance.shape:
            raise ValueError(
                f"{element['name']} wavelength/reflectance shapes differ: "
                f"{wavelengths_nm.shape} vs {reflectance.shape}")
        if (not np.all(np.isfinite(wavelengths_nm))
                or not np.all(np.isfinite(reflectance))):
            raise ValueError(f"{element['name']} contains non-finite coating data")
        if np.any((reflectance < 0.0) | (reflectance > 1.0)):
            raise ValueError(f"{element['name']} reflectance lies outside [0, 1]")
        order = np.argsort(wavelengths_nm)
        wavelengths_nm = wavelengths_nm[order]
        if np.any(np.diff(wavelengths_nm) <= 0.0):
            raise ValueError(f"{element['name']} wavelengths are not unique")
        mirrors.append((mirror_index, wavelengths_nm, reflectance[order]))

    reference_wavelengths = mirrors[0][1]
    if any(wavelengths.shape != reference_wavelengths.shape
           or not np.allclose(wavelengths, reference_wavelengths)
           for _, wavelengths, _ in mirrors[1:]):
        raise ValueError("All mirrors must use the same wavelength grid")

    size_wh_mm = (float(elements[0]["width"]) / mm,
                  float(elements[0]["height"]) / mm)
    return (mirrors, len(elements), report["optimizer"].get("curve_mode", "?"),
            size_wh_mm, np.asarray(elements[0]["normal"]), report["optimizer"])


# ── Angle of incidence in the glass ──────────────────────────────────────────

def _incidence_angle_deg(beam_direction, entry_normal, mirror_normal,
                         glass_index) -> float:
    """AOI on the mirror after the beam refracts into the glass, in degrees."""
    beam = np.asarray(beam_direction)
    beam = beam / np.linalg.norm(beam)
    face_normal = np.asarray(entry_normal)
    face_normal = face_normal / np.linalg.norm(face_normal)
    if np.dot(beam, face_normal) > 0:      # snell_refract wants it against the ray
        face_normal = -face_normal
    in_glass, _tir = snell_refract(jnp.asarray(beam), jnp.asarray(face_normal),
                                   refractive_index(air, REFERENCE_WAVELENGTH_NM * nm),
                                   glass_index)
    in_glass = np.asarray(in_glass)
    mirror_unit = np.asarray(mirror_normal)
    mirror_unit = mirror_unit / np.linalg.norm(mirror_unit)
    cos_incidence = abs(float(np.dot(in_glass, mirror_unit)))
    return float(np.degrees(np.arccos(np.clip(cos_incidence, 0.0, 1.0))))


def incidence_angle_range(mirror_normal, num_mirrors, glass_index):
    """(min, max, on_axis) AOI in degrees, swept over the full FOV."""
    geometry = build_perseus_geometry(spacings=spacings_for_count(num_mirrors))
    entry_normal = geometry.aperture.normal   # entry face ‖ the aperture
    fov = FovGrid(PERSEUS_PROJECTOR_DIRECTION, PERSEUS_FOV_AROUND_X,
                  PERSEUS_FOV_AROUND_PROJECTOR_Y, num_x=5, num_y=5)
    angles = [_incidence_angle_deg(direction, entry_normal, mirror_normal,
                                   glass_index)
              for direction in fov.flat_directions]
    on_axis = _incidence_angle_deg(PERSEUS_PROJECTOR_DIRECTION, entry_normal,
                                   mirror_normal, glass_index)
    return min(angles), max(angles), on_axis, sorted(angles)


# ── Projector spectrum → per-wavelength fit weights ──────────────────────────

def projector_spectrum():
    """(wavelengths_nm, radiance normalized to its peak) of the Perseus panel."""
    projector = PlayNitrideLed.create_broadband(
        position=PERSEUS_LIGHT_POSITION, direction=PERSEUS_PROJECTOR_DIRECTION,
        beam_width=PERSEUS_BEAM_WIDTH, beam_height=PERSEUS_BEAM_HEIGHT,
        nx=1, ny=1)
    spec_wavelengths, spec_radiance = projector.spectrum
    spec_radiance = np.asarray(spec_radiance)
    return np.asarray(spec_wavelengths) / float(nm), spec_radiance / spec_radiance.max()


def projector_weights(wavelength_grid_nm) -> list[float]:
    """Weight the fit toward wavelengths the panel actually emits.

    ``0.2 + 0.8·(radiance / peak)`` — every wavelength keeps a ≥0.2 floor so the
    coating stays sane out-of-peak, while the RGB emission bands dominate.
    """
    spec_wavelengths_nm, spec_radiance = projector_spectrum()
    radiance_on_grid = np.interp(wavelength_grid_nm, spec_wavelengths_nm,
                                 spec_radiance)
    return (0.2 + 0.8 * radiance_on_grid / radiance_on_grid.max()).tolist()


def emission_bands(band_nm):
    """Projector emission bands (+ margin) as (start, end) nm, and samples in them."""
    spec_wavelengths_nm, spec_radiance = projector_spectrum()
    grid = np.arange(band_nm[0], band_nm[1] + 1e-9, 1.0)
    emitting = np.interp(grid, spec_wavelengths_nm, spec_radiance) >= EMISSION_THRESHOLD
    widened = np.zeros_like(emitting)
    for center in grid[emitting]:
        widened |= np.abs(grid - center) <= BAND_MARGIN_NM
    bands, start, previous_wavelength = [], None, None
    for wavelength, inside in zip(grid, widened, strict=True):
        if inside and start is None:
            start = wavelength
        if not inside and start is not None:
            bands.append((float(start), float(previous_wavelength)))
            start = None
        previous_wavelength = wavelength
    if start is not None:
        bands.append((float(start), float(grid[-1])))
    return bands, grid[widened][::DISPLAY_STEP_NM]


def band_color_name(band_nm) -> str:
    center = 0.5 * (band_nm[0] + band_nm[1])
    return "blue" if center < 500 else "green" if center < 590 else "red"


def display_sampling(band_nm):
    """Atlas sampling kwargs for the display-Rs region, per DISPLAY_WAVELENGTHS."""
    if DISPLAY_WAVELENGTHS == "led_bands":
        _, points = emission_bands(band_nm)
        return dict(wavelength_points=points.tolist(),
                    weights=projector_weights(points))
    if DISPLAY_WAVELENGTHS == "full":
        return dict(wavelengths=band_nm, num_wavelengths=NUM_WAVELENGTHS,
                    weights=projector_weights(np.linspace(*band_nm, NUM_WAVELENGTHS)))
    raise ValueError(f"DISPLAY_WAVELENGTHS must be 'led_bands' or 'full', "
                     f"got {DISPLAY_WAVELENGTHS!r}")


# ── QWOT seed thickness ──────────────────────────────────────────────────────

def _qwot_thickness_nm(center_wavelength_nm, film_index, medium_index,
                       incidence_deg) -> float:
    """Quarter-wave optical thickness at the in-medium incidence angle."""
    sin_film = medium_index * np.sin(np.radians(incidence_deg)) / film_index
    cos_film = np.sqrt(max(0.0, 1.0 - sin_film ** 2))
    return center_wavelength_nm / (4.0 * film_index * cos_film)


def _sample_curve_for_print(wavelengths_nm, reflectance, num=9):
    """A few ``(wavelength_nm, R)`` probes across the band, for readable print."""
    probes = np.linspace(wavelengths_nm.min(), wavelengths_nm.max(), num)
    return [(float(wl), float(np.interp(wl, wavelengths_nm, reflectance)))
            for wl in probes]


def _atlas_thickness_sigma_nm(thickness_nm: float) -> float:
    """Atlas Gaussian 1σ for a film: its manufacturer's hard ± limit / divisor."""
    return (COATING_MATERIALS.thickness_limit_nm(thickness_nm)
            / ATLAS_TOLERANCE_SIGMA_DIVISOR)


def _seed_layers(materials: CoatingMaterials, thickness_high, thickness_low,
                 glass=GLASS, film_thicknesses=None) -> list:
    """Alternating high/low seed films of ``materials`` embedded in ``glass``.

    ``BONDING_FILM`` (if set) is prepended as a fixed-thickness film facing the
    incident medium. ``film_thicknesses`` (one per optimized film, not
    counting the bonding film) overrides the uniform high/low seed.
    """
    layers = [Layer(material=glass)]
    if BONDING_FILM is not None:
        layers.append(Layer(
            material=CoatingMaterials._resolve(BONDING_FILM["material_path"]),
            thickness=BONDING_FILM["thickness_nm"],
            thickness_tolerance=_atlas_thickness_sigma_nm(BONDING_FILM["thickness_nm"]),
            vary_thickness=False,
        ))
    for film_index in range(NUM_SEED_FILMS):
        is_high = film_index % 2 == 0
        if film_thicknesses is not None:
            thickness = float(film_thicknesses[film_index])
        else:
            thickness = thickness_high if is_high else thickness_low
        layers.append(Layer(
            material=(materials.high_index_material if is_high
                      else materials.low_index_material),
            thickness=thickness,
            thickness_bounds=THICKNESS_BOUNDS_NM,
            thickness_tolerance=_atlas_thickness_sigma_nm(thickness),
            vary_thickness=True,
            **materials.film_options(is_high),
        ))
    layers.append(Layer(material=glass))

    return layers

# ── Multi-target spec for one mirror ─────────────────────────────────────────

def suppression_wavelengths_nm() -> np.ndarray:
    """Sample wavelengths of every suppression target (and its tolerance check)."""
    return np.linspace(*SUPPRESSION_BAND_NM, SUPPRESSION_NUM_WAVELENGTHS)


def ghost_visibility(wavelengths_nm) -> np.ndarray:
    """Per-wavelength visibility the suppression targets optimize (peak 1).

    ``"sun_eye"``: daylight × photopic eye, floored at
    ``SUPPRESSION_VISIBILITY_FLOOR``; ``"flat"``: ones.
    """
    if SUPPRESSION_SPECTRAL_WEIGHTING == "sun_eye":
        floor = SUPPRESSION_VISIBILITY_FLOOR
        return floor + (1.0 - floor) * sun_ghost_visibility_np(wavelengths_nm)
    if SUPPRESSION_SPECTRAL_WEIGHTING == "flat":
        return np.ones(np.shape(wavelengths_nm))
    raise ValueError(f"SUPPRESSION_SPECTRAL_WEIGHTING must be 'sun_eye' or 'flat', "
                     f"got {SUPPRESSION_SPECTRAL_WEIGHTING!r}")


def _suppression_sample_weights(soft_max_power: float) -> list[float]:
    """Atlas per-wavelength weights that make the merit see ``visibility · R``.

    Atlas weights multiply each sample's *loss term*, not its residual: a mean
    sums ``w·R²`` and a soft max sums ``w·R^(2p)``. So the visibility ``v`` is
    raised to the same power — ``v²`` (mean) or ``v^(2p)`` (soft max) — which
    makes the region loss the mean / soft max of ``(v·R)²``. A plain ``w = v``
    would only scale a soft max by ``v^(1/p)``: 420 nm, ~270× less visible,
    would count just ~2× less (p = 8).
    """
    visibility = ghost_visibility(suppression_wavelengths_nm())
    exponent = 2.0 * soft_max_power if SUPPRESSION_AGGREGATE == "soft_max" else 2.0
    return (visibility ** exponent).tolist()


def build_mirror_target(target_wavelengths_nm, target_reflectance, aoi_range,
                        band_nm, sampling, suppression_weight) -> MultiTarget:
    """Display Rs (match R(λ)) + suppression regions (≤ 0).

    The display target spans ``band_nm``; the suppression regions span
    ``SUPPRESSION_BAND_NM``, weighted by ``SUPPRESSION_SPECTRAL_WEIGHTING``.
    """
    def target_curve(wavelength_nm):
        return float(np.interp(wavelength_nm, target_wavelengths_nm, target_reflectance))

    regions = [
        Target(angles=aoi_range, num_angles=NUM_ANGLES, polarization=POLARIZATION,
               reflectance=target_curve, name="display Rs", **sampling),
    ]
    soft_max_power = Target.__dataclass_fields__["soft_max_power"].default
    suppression_weights = _suppression_sample_weights(soft_max_power)
    for region in SUPPRESSION_REGIONS:
        regions.append(Target(
            wavelength_points=suppression_wavelengths_nm().tolist(),
            angles=region["angles_deg"], num_angles=region["num_angles"],
            polarization=region.get("polarization", "both"), reflectance=0.0, goal="at_most",
            aggregate=SUPPRESSION_AGGREGATE, soft_max_power=soft_max_power,
            weights=suppression_weights, weight=suppression_weight,
            name=region["name"]))
    return MultiTarget(regions=regions)


def _rebase_tolerances(layers):
    """Rebase each film's tolerance sigma on its current thickness (in place)."""
    for layer in layers[1:-1]:
        layer.thickness_tolerance = _atlas_thickness_sigma_nm(layer.thickness)
    return layers


# ── L-BFGS-B progress reporting ──────────────────────────────────────────────

def _stop_reason(message) -> str:
    text = str(message).upper()
    if "REDUCTION OF F" in text:
        return "converged (relative Δmerit ≤ ftol)"
    if "PROJECTED GRADIENT" in text:
        return "converged (|projected gradient| ≤ gtol)"
    if "ITERATIONS REACHED LIMIT" in text or "MAXITER" in text:
        return "stopped: iteration limit"
    if "FUNCTION EVALUATIONS" in text or "MAXFUN" in text:
        return "stopped: evaluation limit"
    return str(message).strip()


def _projected_gradient(x, gradient, bounds):
    """(norm of the projected gradient, number of variables at a bound)."""
    x = np.asarray(x, dtype=float)
    gradient = np.asarray(gradient, dtype=float)
    if bounds is None:
        return float(np.linalg.norm(gradient)), 0
    if hasattr(bounds, "lb"):
        lower, upper = np.asarray(bounds.lb, float), np.asarray(bounds.ub, float)
    else:
        lower = np.array([low for low, _ in bounds], dtype=float)
        upper = np.array([high for _, high in bounds], dtype=float)
    span = np.maximum(upper - lower, 1e-12)
    at_lower = (x - lower) <= 1e-6 * span
    at_upper = (upper - x) <= 1e-6 * span
    # A bound blocks the descent direction -g: zero those components.
    projected = np.where((at_lower & (gradient > 0)) | (at_upper & (gradient < 0)),
                         0.0, gradient)
    return float(np.linalg.norm(projected)), int(np.sum(at_lower | at_upper))


class LbfgsProgressReporter:
    """Detailed progress for every L-BFGS-B run of one mirror's design.

    Basin hopping: Atlas builds its local L-BFGS-B searches internally with no
    progress hook, so :func:`_report_basin_local_searches` swaps in
    :meth:`minimize` — a scipy custom minimizer that runs the *same* L-BFGS-B
    with the same options and only adds reporting. Its line is held until the
    basin-hopping callback reports whether the hop was accepted.

    Polish: Atlas forwards a per-iteration callback to scipy, so
    :meth:`polish_callback` collects the iterations and :meth:`report_polish`
    prints the run once it returns.
    """

    def __init__(self, mirror_index: int):
        self.mirror_index = mirror_index
        self.stage = ""
        self.run_number = 0
        self.stage_best = float("inf")
        self.pending_line = None
        self._polish = None

    # ── shared ──────────────────────────────────────────────────────────────
    def _prefix(self, run_label: str) -> str:
        return f"      [mirror {self.mirror_index} | {self.stage:<12} | {run_label:>8}]"

    def _iteration_callback(self, run_label: str, state: dict):
        def on_iteration(intermediate_result):
            state["iterations"] += 1
            state["last_merit"] = float(intermediate_result.fun)
            if LBFGS_PRINT_EVERY and state["iterations"] % LBFGS_PRINT_EVERY == 0:
                print(f"{self._prefix(run_label)}   it {state['iterations']:>4}  "
                      f"merit={state['last_merit']:.6e}", flush=True)
        return on_iteration

    # ── basin hopping local searches ────────────────────────────────────────
    def start_stage(self, label: str) -> None:
        self.flush()
        self.stage, self.run_number, self.stage_best = label, 0, float("inf")

    def minimize(self, fun, x0, args=(), jac=None, bounds=None, callback=None,
                 maxiter=15000, ftol=2.220446049250313e-09, **unused):
        """scipy custom-minimizer protocol; runs plain L-BFGS-B with reporting."""
        self.flush()                       # a previous hop that got no verdict
        run_label = "start" if self.run_number == 0 else f"hop {self.run_number}"
        self.run_number += 1
        start_time = time.perf_counter()
        start_merit = float(fun(x0, *args))
        result = scipy.optimize.minimize(
            fun, x0, args=args, jac=jac, method="L-BFGS-B", bounds=bounds,
            options={"maxiter": maxiter, "ftol": ftol},
            callback=self._iteration_callback(run_label, {"iterations": 0}))
        elapsed = time.perf_counter() - start_time
        gradient = result.jac if getattr(result, "jac", None) is not None else jac(result.x)
        gradient_norm, at_bounds = _projected_gradient(result.x, gradient, bounds)
        end_merit = float(result.fun)
        change = 100.0 * (end_merit - start_merit) / start_merit if start_merit else 0.0
        self.pending_line = (
            f"{self._prefix(run_label)} it {result.nit:>3}/{maxiter} nfev {result.nfev:>4}  "
            f"merit {start_merit:.4e} → {end_merit:.4e} ({change:+6.1f}%)  "
            f"|pg| {gradient_norm:.1e}  at-bound {at_bounds}/{len(np.asarray(x0))}  "
            f"{elapsed:5.1f}s  {_stop_reason(result.message)}",
            end_merit, bool(result.success))
        if callback is not None:
            callback(result.x)
        return result

    def hop_verdict(self, accepted) -> None:
        """Basin-hopping callback: attach accept / reject to the pending line."""
        if self.pending_line is None:
            return
        line, end_merit, converged = self.pending_line
        self.pending_line = None
        # scipy stores only accepted hops, so "best" means best design *kept*.
        if accepted:
            note = "  ★ best kept" if end_merit < self.stage_best else ""
            self.stage_best = min(self.stage_best, end_merit)
        elif end_merit < self.stage_best:
            note = ("  (lower than best kept, discarded: local search did not converge)"
                    if not converged else "  (lower than best kept, discarded)")
        else:
            note = ""
        print(f"{line}  {'accepted' if accepted else 'rejected'}{note}", flush=True)

    def flush(self) -> None:
        if self.pending_line is not None:
            print(self.pending_line[0], flush=True)
            self.pending_line = None

    # ── robust polish ───────────────────────────────────────────────────────
    def polish_callback(self):
        self.flush()
        self.stage = "robust polish"
        self._polish = {"iterations": 0, "last_merit": None, "start": time.perf_counter()}
        return self._iteration_callback("polish", self._polish)

    def report_polish(self, start_merit: float, result) -> None:
        state = self._polish
        end_merit = float(result.merit)
        change = 100.0 * (end_merit - start_merit) / start_merit if start_merit else 0.0
        stop = ("stopped: iteration limit" if state["iterations"] >= POLISH_MAX_ITERATIONS
                else "converged" if result.converged else "stopped (see Atlas result)")
        print(f"{self._prefix('polish')} it {state['iterations']:>3}/{POLISH_MAX_ITERATIONS}  "
              f"robust merit {start_merit:.4e} → {end_merit:.4e} ({change:+6.1f}%)  "
              f"nominal {float(result.nominal_merit):.4e}  "
              f"{time.perf_counter() - state['start']:5.1f}s  {stop}", flush=True)


@contextmanager
def _report_basin_local_searches(reporter):
    """Route Atlas's basin-hopping local L-BFGS-B through ``reporter.minimize``."""
    original = LBFGSOptimizer.get_minimizer_kwargs

    def with_reporting(self, objective, bounds):
        minimizer_kwargs = original(self, objective, bounds)
        minimizer_kwargs["method"] = reporter.minimize
        return minimizer_kwargs

    LBFGSOptimizer.get_minimizer_kwargs = with_reporting
    try:
        yield
    finally:
        LBFGSOptimizer.get_minimizer_kwargs = original
        reporter.flush()


# ── Design one mirror (display fit → suppression ramp → robust polish) ───────

def design_mirror(mirror_index, target_wavelengths_nm, target_reflectance,
                  aoi_range, band_nm, sampling, glass, seed_thickness_high,
                  seed_thickness_low, initial_layers=None, *, seed=None,
                  film_thicknesses=None, display_hops=None, ramp_hops=None,
                  warm_hops=None, warm_label="warm start", polish=True):
    """Staged Atlas design for one mirror; return its (robust-polished) result.

    Fresh (``initial_layers is None``):

    1. basin hopping on the display alone (suppression weight 0);
    2. warm-started basin hopping through ``SUPPRESSION_WEIGHT_RAMP`` up to
       ``SUPPRESSION_WEIGHT`` — raising the weight gradually keeps the design in
       the display-fitting basin instead of jumping straight to suppression;
    3. robust L-BFGS polish of the final multi-target merit under the
       manufacturer's per-layer thickness tolerance.

    Warm start (``initial_layers`` = a previous mirror's final layers): only
    the final-weight stage (``WARM_START_HOPS`` small hops), then the polish.

    Keyword overrides (used by :func:`multi_start_design_mirror`): ``seed``
    (default ``BH_SEED``), ``film_thicknesses`` (random seed stack),
    ``display_hops`` / ``ramp_hops`` / ``warm_hops`` (stage budgets) and
    ``polish=False`` — return the final basin result without the robust
    polish (a screening run; its ``merit`` is the nominal final-weight merit).
    """
    seed = BH_SEED if seed is None else seed
    display_hops = BH_MAX_ITERATIONS if display_hops is None else display_hops
    ramp_hops = RAMP_HOPS if ramp_hops is None else ramp_hops
    warm_hops = WARM_START_HOPS if warm_hops is None else warm_hops
    if initial_layers is None:
        layers = _seed_layers(
            COATING_MATERIALS, thickness_high=seed_thickness_high,
            thickness_low=seed_thickness_low, glass=glass,
            film_thicknesses=film_thicknesses)
        stages = ([(0.0, display_hops, BH_STEPSIZE, "display only")]
                  + [(weight, ramp_hops, RAMP_STEPSIZE, f"ramp {weight:g}")
                     for weight in SUPPRESSION_WEIGHT_RAMP]
                  + [(SUPPRESSION_WEIGHT, ramp_hops, RAMP_STEPSIZE,
                      f"final {SUPPRESSION_WEIGHT:g}")])
    else:
        # Copy: the designer and _rebase_tolerances mutate layers in place, and
        # the previous mirror's recipe must stay as it was saved.
        layers = _rebase_tolerances(copy.deepcopy(list(initial_layers)))
        stages = [(SUPPRESSION_WEIGHT, warm_hops, RAMP_STEPSIZE, warm_label)]
    stage_log = []
    reporter = LbfgsProgressReporter(mirror_index)
    for suppression_weight, hops, stepsize, label in stages:
        target = build_mirror_target(target_wavelengths_nm, target_reflectance,
                                     aoi_range, band_nm, sampling, suppression_weight)
        designer = OpticalDesigner(layers=layers, target=target)
        hop_state = {"hop": 0, "best": float("inf")}

        def hop_progress(x, merit, accept, hop_state=hop_state, label=label):
            hop_state["hop"] += 1
            merit = float(merit)
            marker = "★" if merit < hop_state["best"] else " "
            hop_state["best"] = min(hop_state["best"], merit)
            if LBFGS_PROGRESS:
                reporter.hop_verdict(accept)
            elif VERBOSE_OPTIMIZATION and label == "display only":
                print(f"    mirror {mirror_index}: {label} hop {hop_state['hop']:>3} "
                      f" merit={merit:.4e} best={hop_state['best']:.4e} {marker}", flush=True)

        if LBFGS_PROGRESS:
            reporter.start_stage(label)
            print(f"    mirror {mirror_index}: stage '{label}' — suppression weight "
                  f"{suppression_weight:g}, {hops} hops (step {stepsize:g}) × "
                  f"L-BFGS-B ≤{BH_LOCAL_MAXITER} it, ftol {BH_LOCAL_TOL:g}",
                  flush=True)
        if YIELD_IN_SEARCH and suppression_weight == SUPPRESSION_WEIGHT:
            # Final-weight stage: the yield term joins the merit (see YIELD_IN_SEARCH).
            result_bh = _yield_aware_basin_hopping(
                designer, target, mirror_index, hops, stepsize, seed, hop_progress)
        else:
            with (_report_basin_local_searches(reporter) if LBFGS_PROGRESS
                  else nullcontext()):
                result_bh = designer.optimize(
                    method="basin_hopping", max_iterations=hops,
                    robust=ROBUST_BASIN_HOPPING, num_samples=ROBUST_OPTIMIZATION_SAMPLES,
                    stepsize=stepsize, temperature=BH_TEMPERATURE,
                    local_maxiter=BH_LOCAL_MAXITER, local_tol=BH_LOCAL_TOL,
                    seed=seed, callback=hop_progress)
        regions = {region.name: region for region in result_bh.regions}
        stage_log.append(dict(
            stage=label, suppression_weight=suppression_weight, hops=hops,
            stepsize=stepsize,
            yield_term=bool(YIELD_IN_SEARCH and suppression_weight == SUPPRESSION_WEIGHT),
            merit=float(result_bh.merit),
            worst_violation={name: float(region.worst_violation)
                             for name, region in regions.items()}))
        if VERBOSE_OPTIMIZATION:
            print(f"    mirror {mirror_index}: {label:<12} merit={result_bh.merit:.4e}  "
                  + "  ".join(f"{name} worst {100 * region.worst_violation:.2f}"
                              + ("pp" if region.goal == "match" else "%")
                              for name, region in regions.items()), flush=True)
        layers = _rebase_tolerances(result_bh.layers)

    if not polish:
        result_bh.stages = stage_log
        result_bh.seed = seed
        return result_bh

    final_target = designer.target
    polished_designer = OpticalDesigner(layers=layers, target=final_target)
    polish_start_merit = None
    if LBFGS_PROGRESS:
        print(f"    mirror {mirror_index}: robust polish — L-BFGS-B ≤{POLISH_MAX_ITERATIONS} it, "
              f"{ROBUST_OPTIMIZATION_SAMPLES} tolerance samples per evaluation", flush=True)
    result_polished = polished_designer.optimize(
        method="lbfgs", max_iterations=POLISH_MAX_ITERATIONS,
        robust=True, num_samples=ROBUST_OPTIMIZATION_SAMPLES,
        callback=reporter.polish_callback() if LBFGS_PROGRESS else None)
    if LBFGS_PROGRESS:
        # Atlas does not return the starting robust merit; the polish starts
        # from the final basin design, so report its merit before the polish.
        polish_start_merit = float(
            polished_designer.optimize(method="lbfgs", max_iterations=0, robust=True,
                                       num_samples=ROBUST_OPTIMIZATION_SAMPLES).merit)
        reporter.report_polish(polish_start_merit, result_polished)
    if ROBUST_BASIN_HOPPING and result_bh.merit < result_polished.merit:
        # Both merits are robust, so they are comparable.
        result = result_bh
    else:
        # A nominal basin merit is not comparable with the robust polish:
        # the robust design is the one meant for manufacture.
        result = result_polished
    result.selected_stage = "polish" if result is result_polished else "basin_hopping"
    result.basin_merit = float(result_bh.merit)
    result.polish_merit = float(result_polished.merit)
    result.stages = stage_log
    result.start = "fresh" if initial_layers is None else "warm"
    result.seed = seed
    result.multi_start = None
    result.seed_loop = None
    result.yield_polish = None
    return _attach_spectra(result)


def _attach_spectra(result):
    """Rebase tolerances and store the final Rs/Rp/Ts/Tp on the display grid."""
    # Ensure the exported recipe records the tolerance at its final thickness.
    _rebase_tolerances(result.layers)
    stack = Stack(layers=result.layers)
    reflectance, transmittance = compute_rt_polarized(
        stack,
        jnp.asarray(result.wavelengths_nm) * 1e-9,
        jnp.deg2rad(jnp.asarray(result.angles_deg)),
        stack.get_thickness_array(),
        stack.get_tunable_n_array(),
        _precompute_fixed_nk_data(stack),
    )
    result.reflectance = reflectance[..., 0]
    result.p_reflectance = reflectance[..., 1]
    result.s_transmittance = transmittance[..., 0]
    result.p_transmittance = transmittance[..., 1]
    return result


def _random_film_thicknesses(random_generator) -> list[float]:
    """Random seed thicknesses: high-index films thin-ish, low-index films free."""
    return [float(random_generator.uniform(*(RANDOM_SEED_HIGH_NM if film_index % 2 == 0
                                             else RANDOM_SEED_LOW_NM)))
            for film_index in range(NUM_SEED_FILMS)]


def multi_start_design_mirror(mirror_index, target_wavelengths_nm, target_reflectance,
                              aoi_range, band_nm, sampling, glass, seed_thickness_high,
                              seed_thickness_low):
    """Screen ``MULTI_START_COUNT`` starts, refine the best, return the winner.

    Every start is a short fresh search (see ``MULTI_START_COUNT``); the
    ``MULTI_START_REFINE`` lowest final-weight merits continue with
    ``REFINE_HOPS`` final-weight hops and the robust polish, and the lowest
    robust merit wins. Screening merits are nominal and refined merits are
    robust, so only like is compared with like. The returned result carries a
    ``multi_start`` log of every start.
    """
    common = (mirror_index, target_wavelengths_nm, target_reflectance, aoi_range,
              band_nm, sampling, glass, seed_thickness_high, seed_thickness_low)
    random_generator = np.random.default_rng(BH_SEED + 1000 * mirror_index)
    screened = []
    for start_index in range(MULTI_START_COUNT):
        film_thicknesses = (None if start_index == 0
                            else _random_film_thicknesses(random_generator))
        start_time = time.perf_counter()
        screen = design_mirror(
            *common, seed=BH_SEED + start_index, film_thicknesses=film_thicknesses,
            display_hops=SCREEN_DISPLAY_HOPS, ramp_hops=SCREEN_RAMP_HOPS, polish=False)
        screened.append(dict(
            start=start_index, seed=BH_SEED + start_index,
            seed_stack="standard" if film_thicknesses is None else "random",
            seed_thicknesses_nm=film_thicknesses,
            screen_merit=float(screen.merit),
            screen_worst_violation=screen.stages[-1]["worst_violation"],
            screen_time_s=round(time.perf_counter() - start_time, 1),
            layers=screen.layers))
        print(f"    mirror {mirror_index}: screen {start_index + 1}/{MULTI_START_COUNT} "
              f"({screened[-1]['seed_stack']} stack, seed {BH_SEED + start_index}) "
              f"merit {screen.merit:.4e}  "
              + "  ".join(f"{name} {100 * value:.2f}" for name, value in
                          screened[-1]["screen_worst_violation"].items())
              + f"  [{screened[-1]['screen_time_s']:.0f}s]", flush=True)

    ranked = sorted(screened, key=lambda entry: entry["screen_merit"])
    screen_merits = np.array([entry["screen_merit"] for entry in screened])
    print(f"    mirror {mirror_index}: screened merits min {screen_merits.min():.4e} / "
          f"median {np.median(screen_merits):.4e} / max {screen_merits.max():.4e} "
          f"(spread ×{screen_merits.max() / screen_merits.min():.1f}); refining starts "
          + ", ".join(str(entry["start"]) for entry in ranked[:MULTI_START_REFINE]),
          flush=True)

    best_result = None
    for entry in ranked[:MULTI_START_REFINE]:
        refined = design_mirror(*common, initial_layers=entry["layers"], seed=entry["seed"],
                                warm_hops=REFINE_HOPS, warm_label=f"refine {entry['start']}")
        entry["refined_merit"] = float(refined.merit)
        print(f"    mirror {mirror_index}: refined start {entry['start']}: robust merit "
              f"{refined.merit:.4e} (screen {entry['screen_merit']:.4e})", flush=True)
        if best_result is None or refined.merit < best_result.merit:
            best_result, best_entry = refined, entry

    best_result.start = f"multi-start (start {best_entry['start']})"
    best_result.multi_start = dict(
        count=MULTI_START_COUNT, refined=MULTI_START_REFINE,
        screen_display_hops=SCREEN_DISPLAY_HOPS, screen_ramp_hops=SCREEN_RAMP_HOPS,
        refine_hops=REFINE_HOPS, winner=best_entry["start"],
        starts=[{key: value for key, value in entry.items() if key != "layers"}
                for entry in screened])
    return best_result


# ── Yield term (manufacturing yield inside the cost function) ───────────────

def _yield_term_function(stack, param_layout, display_target, mirror_index, fixed_nk_data,
                         num_samples):
    """Return params → (yield term, worst normalized violation per simulated build).

    Builds are ``num_samples`` fixed Sobol draws, uniform within each film's
    ± thickness limit (as in :func:`validate_manufacturing_tolerance`, but with
    YIELD_RANDOM_SEED, so the validation stays an independent check). Each
    build is judged like the display spec: its worst normalized violation
    (:func:`display_spec_violation`, ≤ 1 passes) over the display target's
    angles. The term is the mean softplus hinge of the violation's excess over
    1 — the expected spec violation: a failing build adds its excess (so the
    gradient never vanishes), a passing one adds ~0.
    """
    if num_samples <= 0 or num_samples & (num_samples - 1):
        raise ValueError("yield sample counts must be positive powers of two")
    base_thicknesses = np.asarray(stack.get_thickness_array())      # films only
    thickness_limits_nm = np.array([COATING_MATERIALS.thickness_limit_nm(thickness)
                                    for thickness in base_thicknesses])
    unit_samples = qmc.Sobol(d=base_thicknesses.size, scramble=True,
                             seed=YIELD_RANDOM_SEED + mirror_index).random_base2(
        m=int(np.log2(num_samples)))
    thickness_errors = jnp.asarray((2.0 * unit_samples - 1.0) * thickness_limits_nm[None, :])
    wavelengths = jnp.asarray(display_target.get_wavelength_array())   # m
    angles = jnp.asarray(display_target.get_angle_array())             # rad
    target = jnp.asarray(display_target.get_target_reflectance())[:, None]
    color_matrix = jnp.asarray(_display_color_matrix(np.asarray(wavelengths) * 1e9))

    def yield_term(params):
        thicknesses, tunable_indices = param_layout.unpack(params)

        def worst_error(errors):
            reflectance, _ = compute_rt_polarized(
                stack, wavelengths, angles, thicknesses + errors, tunable_indices,
                fixed_nk_data)
            return display_spec_violation(reflectance[..., 0], target, color_matrix)

        worst_errors = jax.vmap(worst_error)(thickness_errors)
        excess = YIELD_HINGE_WIDTH * jax.nn.softplus(
            (worst_errors - 1.0) / YIELD_HINGE_WIDTH)
        return jnp.mean(excess), worst_errors

    return yield_term


def _yield_aware_basin_hopping(designer, target, mirror_index, hops, stepsize, seed,
                               callback):
    """Basin hopping on nominal merit + YIELD_WEIGHT · yield term (search samples)."""
    stack = designer.stack
    param_layout = ParamLayout.from_stack(stack)
    fixed_nk_data = _precompute_fixed_nk_data(stack)
    nominal_merit = get_jit_merit(stack, target, param_layout, fixed_nk_data)
    yield_term = _yield_term_function(stack, param_layout, target.regions[0], mirror_index,
                                      fixed_nk_data, YIELD_SEARCH_SAMPLES)
    objective = jax.jit(lambda params: nominal_merit(params)
                        + YIELD_WEIGHT * yield_term(params)[0])
    optimizer = BasinHoppingOptimizer(
        n_iterations=hops, temperature=BH_TEMPERATURE, stepsize=stepsize,
        local_optimizer=LBFGSOptimizer(maxiter=BH_LOCAL_MAXITER, tol=BH_LOCAL_TOL),
        seed=seed, callback=callback)
    found = optimizer.optimize(objective, param_layout.pack_initial(stack),
                               param_layout.get_scipy_bounds())
    return designer._build_result(stack, found.params, param_layout, found.merit,
                                  found.history)


def _result_at_layers(layers, target):
    """Atlas result object exactly at ``layers`` (robust merit, regions, spectra).

    ``optimize(max_iterations=0)`` is not a pure evaluation: L-BFGS-B still
    takes a step (≈0.1 nm on 2026-12-28), so the result is built directly.
    """
    designer = OpticalDesigner(layers=layers, target=target)
    stack = designer.stack
    param_layout = ParamLayout.from_stack(stack)
    params = param_layout.pack_initial(stack)
    fixed_nk_data = _precompute_fixed_nk_data(stack)
    # Same perturbations as Atlas's robust polish (its default seed, 42).
    perturbations = generate_perturbations(
        param_layout.total_params, ROBUST_OPTIMIZATION_SAMPLES,
        param_layout.get_tolerances_normalized())
    robust_merit = float(compute_robust_merit(params, stack, target, param_layout,
                                              perturbations, fixed_nk_data))
    return designer._build_result(stack, params, param_layout, robust_merit, [])


def yield_polish(result, final_target, mirror_index):
    """L-BFGS-B on robust merit + YIELD_WEIGHT · yield term (YIELD_SAMPLES builds).

    The robust term is Atlas's robust merit with the robust polish's own
    perturbation samples, and the builds are fixed per mirror, so ``score``
    is comparable across starts of one mirror. Returns a new result (the
    input one if the score did not improve) with a ``yield_polish`` log.
    """
    stack = Stack(layers=result.layers)
    param_layout = ParamLayout.from_stack(stack)
    if param_layout.has_relative_tolerances:
        raise NotImplementedError("the yield term supports absolute thickness tolerances only")
    fixed_nk_data = _precompute_fixed_nk_data(stack)
    # Atlas's optimize() draws its robust samples with its default seed (42).
    perturbations = generate_perturbations(
        param_layout.total_params, ROBUST_OPTIMIZATION_SAMPLES,
        param_layout.get_tolerances_normalized())
    yield_term = _yield_term_function(stack, param_layout, final_target.regions[0],
                                      mirror_index, fixed_nk_data, YIELD_SAMPLES)

    def score(params):
        robust_merit = compute_robust_merit(params, stack, final_target, param_layout,
                                            perturbations, fixed_nk_data)
        expected_excess, worst_errors = yield_term(params)
        return (robust_merit + YIELD_WEIGHT * expected_excess,
                (robust_merit, expected_excess, worst_errors))

    score_and_gradient = jax.jit(jax.value_and_grad(score, has_aux=True))

    def evaluate(params):
        (value, (robust_merit, expected_excess, worst_errors)), _ = score_and_gradient(
            jnp.asarray(params))
        worst_errors = np.asarray(worst_errors)
        return dict(score=float(value), robust_merit=float(robust_merit),
                    expected_excess=float(expected_excess),
                    sample_yield=float(np.mean(worst_errors <= 1.0)),
                    worst_error_median=float(np.median(worst_errors)))

    def objective(params):
        (value, _), gradient = score_and_gradient(jnp.asarray(params))
        return float(value), np.asarray(gradient, dtype=float)

    start_params = np.asarray(param_layout.pack_initial(stack), dtype=float)
    before = evaluate(start_params)
    if YIELD_POLISH:
        optimum = scipy.optimize.minimize(
            objective, start_params, jac=True, method="L-BFGS-B",
            bounds=param_layout.get_scipy_bounds(),
            options=dict(maxiter=YIELD_POLISH_MAX_ITERATIONS))
        after, iterations, stop = evaluate(optimum.x), int(optimum.nit), _stop_reason(optimum.message)
    else:
        optimum, after, iterations, stop = None, before, 0, "scored only (YIELD_POLISH off)"
    log = dict(weight=YIELD_WEIGHT, samples=YIELD_SAMPLES, hinge_width=YIELD_HINGE_WIDTH,
               random_seed=YIELD_RANDOM_SEED + mirror_index, iterations=iterations, stop=stop,
               before=before, after=after, improved=after["score"] < before["score"])
    if not log["improved"]:
        result.yield_polish = {**log, "score": before["score"]}
        return result

    thicknesses, _ = param_layout.unpack(jnp.asarray(optimum.x))
    layers = copy.deepcopy(list(result.layers))
    for layer, thickness in zip(layers[1:-1], np.asarray(thicknesses), strict=True):
        if layer.vary_thickness:
            layer.thickness = float(thickness)
    _rebase_tolerances(layers)
    polished = _result_at_layers(layers, final_target)
    for name in ("start", "seed", "stages", "multi_start", "seed_loop", "basin_merit"):
        setattr(polished, name, getattr(result, name, None))
    polished.polish_merit = float(result.merit)
    polished.selected_stage = "yield polish"
    polished.yield_polish = {**log, "score": after["score"]}
    return _attach_spectra(polished)


# ── Seed loop (parallel, independent per mirror) ─────────────────────────────

def _design_context():
    """Saved system, AOI range, display sampling and seed stack (shared setup)."""
    report_dir = REPORT_DIR or _latest_report_dir()
    (mirrors, num_mirrors, curve_mode, size_wh_mm, mirror_normal,
     source_optimizer) = load_report(report_dir)
    glass_index = float(refractive_index(GLASS, REFERENCE_WAVELENGTH_NM * nm))
    aoi_min, aoi_max, aoi_on_axis, fov_ray_angles = incidence_angle_range(
        mirror_normal, num_mirrors, glass_index)
    aoi_design = 0.5 * (aoi_min + aoi_max)
    COATING_MATERIALS.validate()
    # Tunable films are evaluated at their seed index (not Atlas's mid-range
    # default), so the low-index QWOT seed matches the films actually seeded.
    high_index = COATING_MATERIALS.seed_index_at(True, REFERENCE_WAVELENGTH_NM)
    low_index = COATING_MATERIALS.seed_index_at(False, REFERENCE_WAVELENGTH_NM)
    band = (float(mirrors[0][1].min()), float(mirrors[0][1].max()))
    bands, _ = emission_bands(band)
    return SimpleNamespace(
        report_dir=report_dir, mirrors=mirrors, num_mirrors=num_mirrors,
        curve_mode=curve_mode, size_wh_mm=size_wh_mm, mirror_normal=mirror_normal,
        source_optimizer=source_optimizer, glass_index=glass_index,
        aoi_min=aoi_min, aoi_max=aoi_max, aoi_range=(aoi_min, aoi_max),
        aoi_on_axis=aoi_on_axis, fov_ray_angles=fov_ray_angles, aoi_design=aoi_design,
        high_index=high_index, low_index=low_index,
        seed_thickness_high=SEED_THICKNESS_HIGH_NM,
        seed_thickness_low=_qwot_thickness_nm(
            REFERENCE_WAVELENGTH_NM, low_index, glass_index, aoi_design),
        band=band, bands=bands, sampling=display_sampling(band))


def _previous_film_thicknesses(path) -> dict:
    """Optimized film thicknesses per mirror from a saved design.

    Only mirrors whose saved layers match the current film layout (bonding
    film, NUM_SEED_FILMS alternating high/low films) are returned.
    """
    if path is None or not Path(path).is_file():
        print(f"seed loop     : no previous design at {path}; start 0 uses the standard stack")
        return {}
    layout = [layer.material.name for layer in _seed_layers(
        COATING_MATERIALS, SEED_THICKNESS_HIGH_NM, SEED_THICKNESS_HIGH_NM)[1:-1]]
    bonding_offset = 0 if BONDING_FILM is None else 1
    films = {}
    for record in json.loads(Path(path).read_text())["mirrors"]:
        layers = record["result"]["layers"]
        if [layer["material"] for layer in layers] != layout:
            print(f"seed loop     : mirror {record['index']} in {path} has another film "
                  "layout; its start 0 uses the standard stack")
            continue
        films[record["index"]] = [layer["thickness_nm"] for layer in layers][bonding_offset:]
    return films


_SEED_LOOP_WORKER_STATE = {}


def _config_snapshot() -> dict:
    """Plain-value UPPER_CASE settings, so workers see runtime overrides too.

    Spawned workers re-import this module, which would reset any setting a
    driver script changed at runtime (e.g. NUM_SEED_FILMS in a sweep).
    """
    plain = (bool, int, float, str, tuple, list, dict, type(None))
    return {name: value for name, value in globals().items()
            if name.isupper() and not name.startswith("_") and isinstance(value, plain)}


def _seed_loop_worker_init(core_queue, config):
    """Apply the parent's settings and silence progress output (once per process)."""
    globals().update(config)
    globals().update(LBFGS_PROGRESS=False, VERBOSE_OPTIMIZATION=False)
    _SEED_LOOP_WORKER_STATE["core_queue"] = core_queue


def _seed_loop_fingerprint() -> str:
    """Hash of the settings that shape a start's result (checkpoint folder name)."""
    ignored = {"SEED_LOOP_WORKERS", "SEED_LOOP_WORKER_MEMORY_GB", "SEED_LOOP_COUNT",
               "SEED_LOOP_CHECKPOINT_ROOT", "MIRROR_INDICES", "OUTPUT_ROOT", "LBFGS_PROGRESS",
               "VERBOSE_OPTIMIZATION", "SAVE_PER_MIRROR_PLOTS", "SAVE_ANGULAR_MAPS",
               "TOLERANCE_VALIDATION_SAMPLES", "TOLERANCE_VALIDATION_BATCH_SIZE"}
    settings = {name: value for name, value in _config_snapshot().items()
                if name not in ignored}
    previous = Path(PREVIOUS_DESIGN_JSON) if PREVIOUS_DESIGN_JSON else None
    settings["previous_design_sha256"] = (hashlib.sha256(previous.read_bytes()).hexdigest()
                                          if previous is not None and previous.is_file() else None)
    settings["source_report"] = str(REPORT_DIR or _latest_report_dir())
    settings["coating_materials"] = COATING_MATERIALS.describe()
    settings["glass"] = GLASS.name
    return hashlib.sha256(json.dumps(settings, sort_keys=True, default=str).encode()).hexdigest()[:12]


def _seed_loop_checkpoint_path(mirror_index, start_index) -> Path:
    return (Path(SEED_LOOP_CHECKPOINT_ROOT) / _seed_loop_fingerprint()
            / f"mirror_{mirror_index}_start_{start_index:02d}.json")


def _seed_loop_task(mirror_index, start_index) -> dict:
    """One start of one mirror, pinned to a free core; checkpointed on success."""
    core_queue = _SEED_LOOP_WORKER_STATE["core_queue"]
    core = core_queue.get()
    os.sched_setaffinity(0, {core})
    try:
        entry = _seed_loop_start(mirror_index, start_index)
    finally:
        core_queue.put(core)
    entry["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2)
    path = _seed_loop_checkpoint_path(mirror_index, start_index)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(entry, default=float))
    temporary.replace(path)
    return entry


def _seed_loop_start(mirror_index, start_index) -> dict:
    """One start of one mirror (runs in a worker process); returns its summary."""
    if "context" not in _SEED_LOOP_WORKER_STATE:
        _SEED_LOOP_WORKER_STATE["context"] = _design_context()
        _SEED_LOOP_WORKER_STATE["previous"] = _previous_film_thicknesses(PREVIOUS_DESIGN_JSON)
    context = _SEED_LOOP_WORKER_STATE["context"]
    previous_films = _SEED_LOOP_WORKER_STATE["previous"].get(mirror_index)
    _, wavelengths_nm, reflectance = context.mirrors[mirror_index]
    common = (mirror_index, wavelengths_nm, reflectance, context.aoi_range, context.band,
              context.sampling, GLASS, context.seed_thickness_high, context.seed_thickness_low)
    start_time = time.perf_counter()
    if start_index == 0 and previous_films is not None:
        seed_stack = "previous best"
        result = design_mirror(*common, initial_layers=_seed_layers(
            COATING_MATERIALS, context.seed_thickness_high, context.seed_thickness_low,
            film_thicknesses=previous_films), warm_label="previous best")
    elif start_index == 0:
        seed_stack = "standard"
        result = design_mirror(*common)
    else:
        seed_stack = "random"
        random_generator = np.random.default_rng(BH_SEED + 1000 * mirror_index + start_index)
        result = design_mirror(*common, seed=BH_SEED + start_index,
                               film_thicknesses=_random_film_thicknesses(random_generator))
    # Scores the start (and polishes it if YIELD_POLISH).
    final_target = build_mirror_target(wavelengths_nm, reflectance, context.aoi_range,
                                       context.band, context.sampling, SUPPRESSION_WEIGHT)
    result = yield_polish(result, final_target, mirror_index)
    ghost = angular_report(result, context.aoi_range, context.bands)["metrics"]["perceived_ghost"]
    bonding_offset = 0 if BONDING_FILM is None else 1
    return dict(
        mirror=mirror_index, start=start_index, seed_stack=seed_stack, seed=result.seed,
        score=result.yield_polish["score"],
        robust_merit=float(result.merit),
        expected_excess=result.yield_polish["after" if result.yield_polish["improved"]
                                            else "before"]["expected_excess"],
        sample_yield=result.yield_polish["after" if result.yield_polish["improved"]
                                         else "before"]["sample_yield"],
        spec_max_abs_error=_validation_metrics(result)["s_spec_max_abs_error"],
        spec_violation=_validation_metrics(result)["spec_violation"],
        ghost_mean=ghost["mean"], ghost_delta_xy=ghost["delta_xy"],
        film_thicknesses_nm=[float(layer.thickness)
                             for layer in result.layers[1:-1]][bonding_offset:],
        stages=result.stages, yield_polish=result.yield_polish,
        seconds=round(time.perf_counter() - start_time, 1))


def _rebuild_result(entry, context):
    """Atlas result object for a seed-loop winner (layers from its film thicknesses)."""
    _, wavelengths_nm, reflectance = context.mirrors[entry["mirror"]]
    final_target = build_mirror_target(wavelengths_nm, reflectance, context.aoi_range,
                                       context.band, context.sampling, SUPPRESSION_WEIGHT)
    layers = _seed_layers(COATING_MATERIALS, context.seed_thickness_high,
                          context.seed_thickness_low,
                          film_thicknesses=entry["film_thicknesses_nm"])
    result = _result_at_layers(layers, final_target)
    result.start = f"seed loop (start {entry['start']}, {entry['seed_stack']})"
    result.seed = entry["seed"]
    result.stages = entry["stages"]
    result.multi_start = None
    result.yield_polish = entry["yield_polish"]
    result.selected_stage = ("yield polish" if entry["yield_polish"]
                             and entry["yield_polish"]["improved"] else "polish")
    result.basin_merit = entry["stages"][-1]["merit"]
    result.polish_merit = (entry["yield_polish"]["before"]["robust_merit"]
                           if entry["yield_polish"] else float(result.merit))
    return _attach_spectra(result)


def seed_loop_design_mirrors(mirror_indices, context) -> dict:
    """Run SEED_LOOP_COUNT independent starts per mirror in parallel; keep the best.

    Returns {mirror index: winning result}; each result carries a ``seed_loop``
    log of every start (score, robust merit, soft yield, ghost, time).
    """
    available_cores = sorted(os.sched_getaffinity(0))
    all_tasks = [(mirror_index, start_index) for start_index in range(SEED_LOOP_COUNT)
                 for mirror_index in mirror_indices]
    entries = {mirror_index: [] for mirror_index in mirror_indices}
    tasks = []
    for task in all_tasks:
        path = _seed_loop_checkpoint_path(*task)
        if path.is_file():
            entries[task[0]].append(json.loads(path.read_text()))
        else:
            tasks.append(task)
    available_gb = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2**30
    workers = SEED_LOOP_WORKERS or max(1, min(len(available_cores) - 2,
                                              int(available_gb // SEED_LOOP_WORKER_MEMORY_GB)))
    workers = max(1, min(len(tasks), workers))
    process_context = multiprocessing.get_context("spawn")
    core_queue = process_context.Queue()
    for core in available_cores[-workers:]:
        core_queue.put(core)
    print(f"seed loop     : {len(all_tasks)} starts ({SEED_LOOP_COUNT} × {len(mirror_indices)} "
          f"mirrors), {len(all_tasks) - len(tasks)} resumed from "
          f"{_seed_loop_checkpoint_path(0, 0).parent}; {len(tasks)} to run on {workers} "
          f"single-core workers ({available_gb:.0f} GB available, "
          f"{SEED_LOOP_WORKER_MEMORY_GB:g} GB each)", flush=True)
    # Single-threaded XLA in the workers: one pinned core each.
    parent_xla_flags = os.environ.get("XLA_FLAGS")
    os.environ["XLA_FLAGS"] = "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1"
    try:
        # One start per process: compiled kernels are freed between starts.
        with ProcessPoolExecutor(max_workers=workers, mp_context=process_context,
                                 initializer=_seed_loop_worker_init,
                                 initargs=(core_queue, _config_snapshot()),
                                 max_tasks_per_child=1) as pool:
            futures = {pool.submit(_seed_loop_task, *task): task for task in tasks}
            for finished, future in enumerate(as_completed(futures), len(all_tasks) - len(tasks) + 1):
                try:
                    entry = future.result()
                except BrokenProcessPool as error:
                    raise RuntimeError(
                        "a seed-loop worker died (out of memory? lower SEED_LOOP_WORKERS or raise "
                        "SEED_LOOP_WORKER_MEMORY_GB); finished starts are checkpointed — rerun "
                        "to resume") from error
                entries[entry["mirror"]].append(entry)
                best = min(entries[entry["mirror"]], key=lambda item: item["score"])
                print(f"  [{finished}/{len(all_tasks)}] mirror {entry['mirror']} start "
                      f"{entry['start']:>2} ({entry['seed_stack']}): score {entry['score']:.4e}  "
                      f"robust {entry['robust_merit']:.4e}  excess {entry['expected_excess']:.2f}  "
                      f"sample yield {entry['sample_yield']:.1%}"
                      + f"  ghost {100 * entry['ghost_mean']:.3f}%  "
                      f"violation {entry['spec_violation']:.2f}  "
                      f"[{entry['seconds']:.0f}s, {entry['peak_rss_gb']:.1f} GB]"
                      f"  (mirror best: start {best['start']}, {best['score']:.4e})", flush=True)
    finally:
        if parent_xla_flags is None:
            os.environ.pop("XLA_FLAGS", None)
        else:
            os.environ["XLA_FLAGS"] = parent_xla_flags

    results = {}
    for mirror_index, mirror_entries in entries.items():
        mirror_entries.sort(key=lambda item: item["start"])
        winner = min(mirror_entries, key=lambda item: item["score"])
        result = _rebuild_result(winner, context)
        scores = np.array([item["score"] for item in mirror_entries])
        result.seed_loop = dict(
            count=SEED_LOOP_COUNT, previous_design=PREVIOUS_DESIGN_JSON,
            winner=winner["start"],
            score_min=float(scores.min()), score_median=float(np.median(scores)),
            starts=[{key: value for key, value in item.items()
                     if key not in ("stages", "film_thicknesses_nm")} for item in mirror_entries])
        print(f"    mirror {mirror_index}: winner start {winner['start']} "
              f"({winner['seed_stack']}), score {winner['score']:.4e} "
              f"(median {np.median(scores):.4e})", flush=True)
        results[mirror_index] = result
    return results


# ── Per-mirror angular report ────────────────────────────────────────────────

def _angle_mask(low_deg, high_deg):
    return (low_deg <= ANGULAR_ANGLES_DEG) & (high_deg >= ANGULAR_ANGLES_DEG)


def angular_report(result, aoi_range, bands) -> dict:
    """R(λ, θ) over 0–85° for s, p and unpolarized, plus region metrics.

    ``display`` — projector-weighted Rs over the FOV and per LED color, Rp and
    unpolarized R at the display angles; ``regions`` — worst / mean
    reflectance in each suppression region and where the worst sits;
    ``ghost_product`` — product of the worst (and mean) unpolarized R of all
    measured regions (suppressed + monitored), which is how a two-reflection
    TIR ghost scales; ``perceived_ghost`` — that product per wavelength, seen
    through sun × eye visibility (the ghost as perceived; per-region
    ``perceived_*`` likewise); ``unconstrained_low`` —
    reflectance below the first suppression region, which no target covers.
    """
    stack = Stack(layers=result.layers)
    reflectance, _ = compute_rt_polarized(
        stack, jnp.asarray(ANGULAR_WAVELENGTHS_NM) * 1e-9,
        jnp.deg2rad(jnp.asarray(ANGULAR_ANGLES_DEG)),
        stack.get_thickness_array(), stack.get_tunable_n_array(),
        _precompute_fixed_nk_data(stack))
    reflectance = np.asarray(reflectance)
    maps = {"s": reflectance[..., 0], "p": reflectance[..., 1]}
    maps["unpolarized"] = 0.5 * (maps["s"] + maps["p"])

    spec_wavelengths_nm, spec_radiance = projector_spectrum()
    spectrum_weights = np.interp(ANGULAR_WAVELENGTHS_NM, spec_wavelengths_nm, spec_radiance)
    display = _angle_mask(*aoi_range)
    weighted_rs = (spectrum_weights @ maps["s"][:, display]) / spectrum_weights.sum()
    per_color = {}
    for band in bands:
        in_band = (band[0] <= ANGULAR_WAVELENGTHS_NM) & (band[1] >= ANGULAR_WAVELENGTHS_NM)
        band_weights = spectrum_weights[in_band]
        band_rs = maps["s"][in_band][:, display]
        per_color[band_color_name(band)] = dict(
            band_nm=list(band),
            rs_weighted_mean=float((band_weights @ band_rs).mean() / band_weights.sum()),
            rs_min=float(band_rs.min()), rs_max=float(band_rs.max()),
            rp_mean=float(maps["p"][in_band][:, display].mean()))

    # Perceived metrics always use the physical sun × eye visibility, whatever
    # SUPPRESSION_SPECTRAL_WEIGHTING the optimizer used, so runs stay comparable.
    visibility = sun_ghost_visibility_np(ANGULAR_WAVELENGTHS_NM)
    in_suppression_band = ((SUPPRESSION_BAND_NM[0] <= ANGULAR_WAVELENGTHS_NM)
                           & (SUPPRESSION_BAND_NM[1] >= ANGULAR_WAVELENGTHS_NM))
    regions = {}
    angle_mean_by_region = []       # (λ,) angle-averaged unpolarized R per region
    angle_worst_by_region = []      # (λ,) worst-angle unpolarized R per region
    for region in SUPPRESSION_REGIONS + MONITORED_REGIONS:
        mask = _angle_mask(*region["angles_deg"])
        unpolarized = maps["unpolarized"][:, mask]
        worst_wl, worst_angle = np.unravel_index(unpolarized.argmax(), unpolarized.shape)
        perceived = visibility[:, None] * unpolarized
        perceived_wl, perceived_angle = np.unravel_index(perceived.argmax(), perceived.shape)
        angle_mean_by_region.append(unpolarized.mean(axis=1))
        angle_worst_by_region.append(unpolarized.max(axis=1))
        regions[region["name"]] = dict(
            angles_deg=list(region["angles_deg"]),
            worst_unpolarized=float(unpolarized.max()),
            mean_unpolarized=float(unpolarized.mean()),
            worst_at_nm=float(ANGULAR_WAVELENGTHS_NM[worst_wl]),
            worst_at_deg=float(ANGULAR_ANGLES_DEG[mask][worst_angle]),
            worst_s=float(maps["s"][:, mask].max()),
            worst_p=float(maps["p"][:, mask].max()),
            fraction_above_3pct=float(np.mean(unpolarized > 0.03)),
            worst_in_suppression_band=float(unpolarized[in_suppression_band].max()),
            # visibility·R: the reflection as seen, in units of R at peak visibility.
            perceived_worst=float(perceived.max()),
            perceived_worst_at_nm=float(ANGULAR_WAVELENGTHS_NM[perceived_wl]),
            perceived_worst_at_deg=float(ANGULAR_ANGLES_DEG[mask][perceived_angle]),
            perceived_mean=float(visibility @ unpolarized.mean(axis=1) / visibility.sum()),
            optimized=region in SUPPRESSION_REGIONS)
    # A sun ghost is two reflections at one wavelength (first at 60–75°, last at
    # 10–36°), so its brightness is the per-wavelength product, seen through the
    # sun × eye visibility: the mean uses angle-averaged R, the worst uses the
    # worst angle of every region at the worst wavelength.
    ghost_mean_per_wavelength = np.prod(angle_mean_by_region, axis=0)
    ghost_worst_per_wavelength = np.prod(angle_worst_by_region, axis=0)
    # Ghost color: the ghost spectrum (sunlight × both reflections) through the
    # CIE 1931 observer, compared with sunlight itself. Luminance weighting
    # ignores color, so a dim but saturated (e.g. violet) ghost only shows here.
    daylight = np.interp(ANGULAR_WAVELENGTHS_NM, np.asarray(_D65_TABLE_NM, dtype=float),
                         np.asarray(_D65_TABLE_SPD, dtype=float))
    ghost_xyz = np.asarray(cie1931_xyz_np((daylight * ghost_mean_per_wavelength)[None, :],
                                          ANGULAR_WAVELENGTHS_NM))[0]
    sunlight_xyz = np.asarray(cie1931_xyz_np(daylight[None, :], ANGULAR_WAVELENGTHS_NM))[0]
    ghost_xy = ghost_xyz[:2] / ghost_xyz.sum()
    sunlight_xy = sunlight_xyz[:2] / sunlight_xyz.sum()
    ghost_color_shift = float(np.hypot(*(ghost_xy - sunlight_xy)))
    perceived_ghost = dict(
        mean=float(visibility @ ghost_mean_per_wavelength / visibility.sum()),
        worst=float((visibility * ghost_worst_per_wavelength).max()),
        worst_at_nm=float(ANGULAR_WAVELENGTHS_NM[
            (visibility * ghost_worst_per_wavelength).argmax()]),
        xy=[float(ghost_xy[0]), float(ghost_xy[1])],
        sunlight_xy=[float(sunlight_xy[0]), float(sunlight_xy[1])],
        delta_xy=ghost_color_shift,
        colored=ghost_color_shift > GHOST_COLOR_WARN_DELTA_XY)
    low_edge = min(region["angles_deg"][0] for region in SUPPRESSION_REGIONS)
    below = low_edge > ANGULAR_ANGLES_DEG
    metrics = dict(
        display=dict(
            rs_weighted_range=[float(weighted_rs.min()), float(weighted_rs.max())],
            rs_weighted_mean=float(weighted_rs.mean()),
            per_color=per_color,
            rp_max=float(maps["p"][:, display].max()),
            unpolarized_mean=float(maps["unpolarized"][:, display].mean())),
        regions=regions,
        ghost_product=dict(
            worst=float(np.prod([value["worst_unpolarized"] for value in regions.values()])),
            mean=float(np.prod([value["mean_unpolarized"] for value in regions.values()]))),
        perceived_ghost=perceived_ghost,
        unconstrained_low=dict(
            angles_deg=[0.0, float(low_edge)],
            max_unpolarized=float(maps["unpolarized"][:, below].max()) if below.any() else None,
            mean_unpolarized=float(maps["unpolarized"][:, below].mean()) if below.any() else None),
    )
    return dict(metrics=metrics, maps=maps)


def _print_angular_summary(metrics) -> None:
    display = metrics["display"]
    print(f"    angular: display Rs {100 * display['rs_weighted_range'][0]:.2f}–"
          f"{100 * display['rs_weighted_range'][1]:.2f}% ("
          + ", ".join(f"{color} {100 * values['rs_weighted_mean']:.2f}%"
                      for color, values in display["per_color"].items())
          + f"), Rp max {100 * display['rp_max']:.2f}%, "
            f"unpolarized {100 * display['unpolarized_mean']:.2f}%")
    for name, values in metrics["regions"].items():
        print(f"             {name}{'' if values.get('optimized', True) else ' (not optimized)'}: worst {100 * values['worst_unpolarized']:.2f}% "
              f"@ {values['worst_at_nm']:.0f} nm/{values['worst_at_deg']:.0f}°, "
              f"mean {100 * values['mean_unpolarized']:.2f}% "
              f"(Rs {100 * values['worst_s']:.2f}%, Rp {100 * values['worst_p']:.2f}%); "
              f"in {SUPPRESSION_BAND_NM[0]:.0f}–{SUPPRESSION_BAND_NM[1]:.0f} nm worst "
              f"{100 * values['worst_in_suppression_band']:.2f}%; "
              f"perceived worst {100 * values['perceived_worst']:.2f}% "
              f"@ {values['perceived_worst_at_nm']:.0f} nm, "
              f"perceived mean {100 * values['perceived_mean']:.2f}%")
    low = metrics["unconstrained_low"]
    if low["max_unpolarized"] is not None:
        print(f"             unconstrained {low['angles_deg'][0]:.0f}–{low['angles_deg'][1]:.0f}°: "
              f"max {100 * low['max_unpolarized']:.2f}%, mean {100 * low['mean_unpolarized']:.2f}%;"
              f" ghost product worst {metrics['ghost_product']['worst']:.4f}")
    ghost = metrics["perceived_ghost"]
    print(f"             perceived sun ghost (sun × eye): mean {100 * ghost['mean']:.3f}%, "
          f"worst {100 * ghost['worst']:.3f}% @ {ghost['worst_at_nm']:.0f} nm; "
          f"color xy ({ghost['xy'][0]:.3f}, {ghost['xy'][1]:.3f}) vs sunlight "
          f"({ghost['sunlight_xy'][0]:.3f}, {ghost['sunlight_xy'][1]:.3f}), "
          f"Δxy {ghost['delta_xy']:.3f}"
          + ("  ⚠ COLORED GHOST" if ghost["colored"] else ""))


# ── Serialize one Atlas result ───────────────────────────────────────────────

def _layer_to_dict(layer) -> dict:
    """Serializable view of one film, matching Atlas's own layer schema.

    ``refractive_index`` is the *design variable* — a number for tunable films,
    ``None`` for tabulated ones like the MoveOn set. ``n``/``k`` are the
    resolved physical index from ``Layer.index_at``, which reads the tunable
    parameter or the material's measured dispersion as appropriate.
    """
    nk = layer.index_at(REFERENCE_WAVELENGTH_NM)
    return {
        "material": layer.material.name,
        "thickness_nm": float(layer.thickness),
        "thickness_tolerance_plus_minus_nm": COATING_MATERIALS.thickness_limit_nm(
            layer.thickness),
        "thickness_tolerance_plus_minus_percent": (
            100.0 * COATING_MATERIALS.thickness_limit_nm(layer.thickness)
            / float(layer.thickness)),
        "atlas_thickness_sigma_nm": float(layer.thickness_tolerance),
        "refractive_index": (None if layer.refractive_index is None
                             else float(layer.refractive_index)),
        "n": float(nk.real),
        "k": float(nk.imag),
        "is_tunable": bool(layer.material.is_tunable),
    }


def save_mirror_plot_html(result, angular, aoi_range, path: Path,
                          config_text: str) -> None:
    """Interactive per-mirror report, as a Plotly HTML file.

    1. **Display fit** — Rs/Rp vs wavelength at each display angle against the
       target (replaces Atlas's ``plot_per_angle`` PNG; axes autoscale, so the
       ~2–16% curves are not buried on a 0–1 axis);
    2. **Angular map** — unpolarized R(θ, λ) over 0–85°, with the display band
       and the suppression regions marked;
    3. **Angular profile** — Rs, Rp and unpolarized R vs AOI, weighted by the
       projector spectrum.
    """
    wavelengths_nm = np.asarray(result.wavelengths_nm)
    target = np.asarray(result.target_reflectance)
    achieved_s = np.asarray(result.reflectance)
    achieved_p = np.asarray(result.p_reflectance)
    if achieved_s.ndim == 1:
        achieved_s = achieved_s[:, np.newaxis]
        achieved_p = achieved_p[:, np.newaxis]
    angles_deg = np.asarray(result.angles_deg)
    if len(angles_deg) > 1:
        angle_span = (f"{float(angles_deg[0]):.1f}°–{float(angles_deg[-1]):.1f}° "
                      f"({len(angles_deg)} samples)")
    else:
        angle_span = f"{float(angles_deg[0]):.1f}°"

    figure = make_subplots(
        rows=3, cols=1, vertical_spacing=0.08, row_heights=[0.36, 0.36, 0.28],
        subplot_titles=(
            f"Display fit — S/P reflectance vs target at {angle_span}",
            "Angular map — unpolarized R(θ, λ)",
            "Angular profile — reflectance vs AOI (projector-weighted)"))

    # 1. Display fit: one trace per angle of incidence, coloured across the range.
    colors = sample_colorscale(
        "Viridis", np.linspace(0.1, 0.9, achieved_s.shape[1]).tolist())
    for angle_idx, (angle, color) in enumerate(zip(angles_deg, colors, strict=True)):
        figure.add_trace(go.Scatter(
            x=wavelengths_nm, y=achieved_s[:, angle_idx], mode="lines+markers",
            marker=dict(size=3), name=f"S · {float(angle):.1f}°", legendgroup="display",
            line=dict(color=color, width=1.5),
            hovertemplate="%{x:.1f} nm<br>R=%{y:.4f}<extra>%{fullData.name}</extra>"),
            row=1, col=1)
        figure.add_trace(go.Scatter(
            x=wavelengths_nm, y=achieved_p[:, angle_idx], mode="lines",
            name=f"P · {float(angle):.1f}°", legendgroup="display",
            line=dict(color=color, width=1.5, dash="dot"),
            hovertemplate="%{x:.1f} nm<br>R=%{y:.4f}<extra>%{fullData.name}</extra>"),
            row=1, col=1)
    # Target last so it draws on top of the achieved family.
    figure.add_trace(go.Scatter(
        x=wavelengths_nm, y=target, mode="lines", name="S target", legendgroup="display",
        line=dict(color="black", width=2.5, dash="dash"),
        hovertemplate="%{x:.1f} nm<br>target R=%{y:.4f}<extra>Target</extra>"),
        row=1, col=1)

    # 2. Angular map — sequential single hue (magnitude).
    maps = angular["maps"]
    figure.add_trace(go.Heatmap(
        x=ANGULAR_ANGLES_DEG, y=ANGULAR_WAVELENGTHS_NM, z=100 * maps["unpolarized"],
        colorscale=[[0, "#fcfcfb"], [0.25, "#9ec5f4"], [0.5, "#3987e5"],
                    [0.75, "#1c5cab"], [1, "#0d366b"]],
        colorbar=dict(title="R %", len=0.33, y=0.5),
        hovertemplate="AOI %{x:.0f}°<br>%{y:.0f} nm<br>R %{z:.2f}%<extra></extra>"),
        row=2, col=1)

    # 3. Angular profile, projector-weighted over wavelength.
    spec_wavelengths_nm, spec_radiance = projector_spectrum()
    spectrum_weights = np.interp(ANGULAR_WAVELENGTHS_NM, spec_wavelengths_nm, spec_radiance)
    for polarization in ("s", "p", "unpolarized"):
        curve = 100 * (spectrum_weights @ maps[polarization]) / spectrum_weights.sum()
        figure.add_trace(go.Scatter(
            x=ANGULAR_ANGLES_DEG, y=curve, mode="lines", legendgroup="angular",
            line=dict(color=SERIES_COLORS[polarization], width=2),
            name=SERIES_NAMES[polarization],
            hovertemplate="AOI %{x:.0f}°<br>%{y:.2f}%<extra>"
                          + SERIES_NAMES[polarization] + "</extra>"),
            row=3, col=1)
        # Direct label at the line end (identity is never color-alone).
        figure.add_annotation(x=float(ANGULAR_ANGLES_DEG[-1]), y=float(curve[-1]),
                              text=SERIES_NAMES[polarization], showarrow=False,
                              xanchor="left", font=dict(color="#52514e", size=11),
                              row=3, col=1)
    for row in (2, 3):
        figure.add_vrect(x0=aoi_range[0], x1=aoi_range[1], row=row, col=1,
                         fillcolor="rgba(42,120,214,0.12)", line_width=0,
                         annotation_text="display" if row == 3 else None,
                         annotation_position="top left")
        for region in SUPPRESSION_REGIONS:
            figure.add_vrect(x0=region["angles_deg"][0], x1=region["angles_deg"][1],
                             row=row, col=1, fillcolor="rgba(82,81,78,0.08)",
                             line=dict(color="#52514e", width=1, dash="dot"),
                             annotation_text="suppress" if row == 3 else None,
                             annotation_position="top left")
        for region in MONITORED_REGIONS:
            figure.add_vrect(x0=region["angles_deg"][0], x1=region["angles_deg"][1],
                             row=row, col=1, fillcolor="rgba(0,0,0,0)",
                             line=dict(color="#52514e", width=1, dash="dot"),
                             annotation_text="monitor (not optimized)" if row == 3 else None,
                             annotation_position="top left")

    metrics = angular["metrics"]
    angular_text = "<br>".join(
        [f"display Rs {100 * metrics['display']['rs_weighted_range'][0]:.2f}–"
         f"{100 * metrics['display']['rs_weighted_range'][1]:.2f}%, "
         f"Rp max {100 * metrics['display']['rp_max']:.2f}%"]
        + [f"{name}: worst {100 * values['worst_unpolarized']:.2f}%, "
           f"mean {100 * values['mean_unpolarized']:.2f}%"
           for name, values in metrics["regions"].items()])
    figure.add_annotation(
        text=config_text.replace("\n", "<br>") + "<br>" + angular_text,
        xref="paper", yref="paper", x=0.01, y=1.0, yanchor="bottom",
        showarrow=False, align="left", font=dict(family="monospace", size=11),
        bgcolor="rgba(255,255,255,0.85)", bordercolor="#bbbbbb", borderwidth=1)

    figure.update_xaxes(title_text="Wavelength (nm)", row=1, col=1)
    # Free y-axis: the point of the HTML version is that the reader zooms
    # instead of the author guessing a range.
    figure.update_yaxes(title_text="Reflectance", tickformat=".3f", row=1, col=1)
    figure.update_xaxes(title_text="AOI in glass (°)", range=[0, 85], row=2, col=1)
    figure.update_yaxes(title_text="Wavelength (nm)", row=2, col=1)
    figure.update_xaxes(title_text="AOI in glass (°)", range=[0, 93], row=3, col=1)
    figure.update_yaxes(title_text="Reflectance (%)", rangemode="tozero", row=3, col=1)
    figure.update_layout(
        title=f"Perseus mirror coating — merit={result.merit:.3e}",
        height=1350, margin=dict(t=170), hovermode="closest", template="plotly_white",
        paper_bgcolor="#fcfcfb", plot_bgcolor="#fcfcfb", font=dict(color="#0b0b0b"))
    figure.write_html(str(path), include_plotlyjs="cdn")


def _display_color_matrix(wavelengths_nm) -> np.ndarray:
    """(3, wavelength) matrix: R(λ) on the display grid → XYZ of reflected panel light."""
    wavelengths_nm = np.asarray(wavelengths_nm, dtype=float)
    spec_wavelengths_nm, spec_radiance = projector_spectrum()
    radiance = np.interp(wavelengths_nm, spec_wavelengths_nm, spec_radiance)
    # cie1931_xyz_np is linear in the spectrum: unit spectra give its columns.
    unit_spectra = np.eye(wavelengths_nm.size)
    color_matching = np.stack([np.asarray(cie1931_xyz_np(spectrum, wavelengths_nm),
                                          dtype=float).reshape(-1)[:3]
                               for spectrum in unit_spectra], axis=1)
    return color_matching * radiance[None, :]


def display_spec_errors(rs, target, color_matrix):
    """Luminance error and white-point shift of the reflected panel light, per angle.

    ``rs`` is (..., wavelength, angle), ``target`` (wavelength, 1),
    ``color_matrix`` from :func:`_display_color_matrix`. Returns
    (luminance_error, delta_xy), each (..., angle): relative luminance error
    and CIE 1931 xy distance from the target's reflected white. Works on NumPy
    and JAX arrays.
    """
    xyz = color_matrix @ rs
    expected = color_matrix @ target
    luminance_error = xyz[..., 1, :] / expected[1] - 1.0
    chromaticity = xyz[..., :2, :] / xyz.sum(axis=-2, keepdims=True)
    expected_chromaticity = expected[:2] / expected.sum(axis=0)
    delta_xy = (((chromaticity - expected_chromaticity) ** 2).sum(axis=-2)) ** 0.5
    return luminance_error, delta_xy


def display_spec_violation(rs, target, color_matrix):
    """Worst normalized spec violation over the angles (≤ 1 passes); shape (...).

    max(|luminance error| / TOLERANCE_MAX_LUMINANCE_ERROR, Δxy / TOLERANCE_MAX_DELTA_XY).
    """
    luminance_error, delta_xy = display_spec_errors(rs, target, color_matrix)
    luminance_part = abs(luminance_error) / TOLERANCE_MAX_LUMINANCE_ERROR
    color_part = delta_xy / TOLERANCE_MAX_DELTA_XY
    # Elementwise max written with operators, so NumPy and traced JAX arrays both work.
    worst_part = 0.5 * (luminance_part + color_part + abs(luminance_part - color_part))
    return worst_part.max(axis=-1)


def _display_spec_mask(wavelengths_nm) -> np.ndarray:
    """Display samples the spec is judged on (see TOLERANCE_SPEC_WAVELENGTHS)."""
    wavelengths_nm = np.asarray(wavelengths_nm, dtype=float)
    if TOLERANCE_SPEC_WAVELENGTHS == "all":
        return np.ones(wavelengths_nm.shape, dtype=bool)
    if TOLERANCE_SPEC_WAVELENGTHS == "emission":
        spec_wavelengths_nm, spec_radiance = projector_spectrum()
        return np.interp(wavelengths_nm, spec_wavelengths_nm, spec_radiance) >= EMISSION_THRESHOLD
    raise ValueError(f"TOLERANCE_SPEC_WAVELENGTHS must be 'emission' or 'all', "
                     f"got {TOLERANCE_SPEC_WAVELENGTHS!r}")


def _display_spectrum_weights(wavelengths_nm) -> np.ndarray:
    """Projector radiance (peak-normalized) at the display samples."""
    spec_wavelengths_nm, spec_radiance = projector_spectrum()
    return np.interp(np.asarray(wavelengths_nm, dtype=float), spec_wavelengths_nm, spec_radiance)


def _validation_metrics(result) -> dict:
    """Summarize polarization, angular error, and power conservation."""
    target = np.asarray(result.target_reflectance)[:, np.newaxis]
    angles = np.asarray(result.angles_deg)
    rs = np.asarray(result.reflectance)
    rp = np.asarray(result.p_reflectance)
    ts = np.asarray(result.s_transmittance)
    tp = np.asarray(result.p_transmittance)
    if rs.ndim == 1:
        rs = rs[:, np.newaxis]
        rp = rp[:, np.newaxis]
        ts = ts[:, np.newaxis]
        tp = tp[:, np.newaxis]

    s_error = rs - target
    absorption_s = 1.0 - rs - ts
    absorption_p = 1.0 - rp - tp
    rms_by_angle = np.sqrt(np.mean(np.square(s_error), axis=0))
    worst_angle_idx = int(np.argmax(rms_by_angle))
    spec_mask = _display_spec_mask(result.wavelengths_nm)
    spectrum_weights = _display_spectrum_weights(result.wavelengths_nm)
    color_matrix = _display_color_matrix(result.wavelengths_nm)
    luminance_error, delta_xy = display_spec_errors(rs, target, color_matrix)

    per_angle = []
    for angle_idx, angle_deg in enumerate(angles):
        angle_error = s_error[:, angle_idx]
        per_angle.append({
            "angle_deg": float(angle_deg),
            "s_rmse": float(np.sqrt(np.mean(np.square(angle_error)))),
            "s_max_abs_error": float(np.max(np.abs(angle_error))),
            "s_mean_reflectance": float(np.mean(rs[:, angle_idx])),
            "p_mean_reflectance": float(np.mean(rp[:, angle_idx])),
            "p_max_reflectance": float(np.max(rp[:, angle_idx])),
            "s_mean_transmittance": float(np.mean(ts[:, angle_idx])),
            "p_mean_transmittance": float(np.mean(tp[:, angle_idx])),
            "s_mean_absorption": float(np.mean(absorption_s[:, angle_idx])),
            "p_mean_absorption": float(np.mean(absorption_p[:, angle_idx])),
        })

    return {
        "s_target_rmse": float(np.sqrt(np.mean(np.square(s_error)))),
        "s_target_mean_abs_error": float(np.mean(np.abs(s_error))),
        "s_target_max_abs_error": float(np.max(np.abs(s_error))),
        "spec_wavelengths": TOLERANCE_SPEC_WAVELENGTHS,
        "s_spec_max_abs_error": float(np.max(np.abs(s_error[spec_mask]))),
        # The display spec (see TOLERANCE_MAX_LUMINANCE_ERROR / TOLERANCE_MAX_DELTA_XY).
        "luminance_max_relative_error": float(np.max(np.abs(luminance_error))),
        "delta_xy_max": float(np.max(delta_xy)),
        "spec_violation": float(display_spec_violation(rs, target, color_matrix)),
        "luminance_relative_error_per_angle": np.asarray(luminance_error).tolist(),
        "delta_xy_per_angle": np.asarray(delta_xy).tolist(),
        "s_projector_weighted_rmse": float(np.sqrt(
            spectrum_weights @ np.mean(np.square(s_error), axis=1) / spectrum_weights.sum())),
        "worst_angle_deg": float(angles[worst_angle_idx]),
        "worst_angle_s_rmse": float(rms_by_angle[worst_angle_idx]),
        "p_mean_reflectance": float(np.mean(rp)),
        "p_max_reflectance": float(np.max(rp)),
        "s_mean_transmittance": float(np.mean(ts)),
        "p_mean_transmittance": float(np.mean(tp)),
        "s_absorption_mean": float(np.mean(absorption_s)),
        "s_absorption_max": float(np.max(absorption_s)),
        "p_absorption_mean": float(np.mean(absorption_p)),
        "p_absorption_max": float(np.max(absorption_p)),
        "s_reflectance_plus_transmittance_min": float(np.min(rs + ts)),
        "s_reflectance_plus_transmittance_max": float(np.max(rs + ts)),
        "p_reflectance_plus_transmittance_min": float(np.min(rp + tp)),
        "p_reflectance_plus_transmittance_max": float(np.max(rp + tp)),
        "per_angle": per_angle,
    }


def validate_manufacturing_tolerance(result, *, seed: int, band_nm) -> dict:
    """Evaluate bounded thickness and Gaussian index manufacturing errors.

    Every sample is scored on the display (max |Rs − target|, Rp) and on each
    suppression region (worst unpolarized R), so the yield reflects the
    display spec and the percentiles show how robust the suppression is.
    """
    if TOLERANCE_VALIDATION_SAMPLES <= 0 or (
        TOLERANCE_VALIDATION_SAMPLES & (TOLERANCE_VALIDATION_SAMPLES - 1)
    ):
        raise ValueError("TOLERANCE_VALIDATION_SAMPLES must be a positive power of two")
    if TOLERANCE_VALIDATION_BATCH_SIZE <= 0:
        raise ValueError("TOLERANCE_VALIDATION_BATCH_SIZE must be positive")

    stack = Stack(layers=result.layers)
    base_thicknesses = np.asarray(stack.get_thickness_array())
    base_indices = np.asarray(stack.get_tunable_n_array())
    num_thicknesses = base_thicknesses.size
    num_indices = base_indices.size
    dimension = num_thicknesses + num_indices

    sampler = qmc.Sobol(d=dimension, scramble=True, seed=seed)
    unit_samples = sampler.random_base2(
        m=int(np.log2(TOLERANCE_VALIDATION_SAMPLES)))
    thickness_limits_nm = np.array([COATING_MATERIALS.thickness_limit_nm(thickness)
                                    for thickness in base_thicknesses])
    thickness_error = (
        2.0 * unit_samples[:, :num_thicknesses] - 1.0
    ) * thickness_limits_nm[None, :]
    thickness_samples = base_thicknesses[None, :] + thickness_error

    if num_indices:
        # Convert the remaining Sobol coordinates to a zero-mean Gaussian for
        # Atlas's refractive-index 1σ tolerance. Clipping avoids norm.ppf(0/1).
        index_unit = np.clip(
            unit_samples[:, num_thicknesses:], 1e-12, 1.0 - 1e-12)
        index_error = norm.ppf(index_unit) * COATING_MATERIALS.index_tolerance
        index_samples = base_indices[None, :] + index_error
    else:
        index_samples = np.empty((TOLERANCE_VALIDATION_SAMPLES, 0))

    wavelengths = jnp.asarray(result.wavelengths_nm) * 1e-9
    angles = jnp.deg2rad(jnp.asarray(result.angles_deg))
    fixed_nk_data = _precompute_fixed_nk_data(stack)
    target = np.asarray(result.target_reflectance)[:, None]
    spec_mask = _display_spec_mask(result.wavelengths_nm)
    spectrum_weights = _display_spectrum_weights(result.wavelengths_nm)

    # Same wavelengths the suppression targets use; the perceived worst weights
    # each one by sun × eye visibility (always physical, like angular_report).
    region_wavelengths = jnp.asarray(suppression_wavelengths_nm()) * 1e-9
    region_visibility = jnp.asarray(sun_ghost_visibility_np(suppression_wavelengths_nm()))
    suppression_angles = [jnp.deg2rad(jnp.linspace(*region["angles_deg"], region["num_angles"]))
                          for region in SUPPRESSION_REGIONS]

    def evaluate_one(thicknesses, indices):
        reflectance, _ = compute_rt_polarized(
            stack, wavelengths, angles, thicknesses, indices, fixed_nk_data)
        suppression_worst = []
        suppression_perceived_worst = []
        for region_angles in suppression_angles:
            region_reflectance, _ = compute_rt_polarized(
                stack, region_wavelengths, region_angles, thicknesses, indices,
                fixed_nk_data)
            unpolarized = 0.5 * (region_reflectance[..., 0] + region_reflectance[..., 1])
            suppression_worst.append(jnp.max(unpolarized))
            suppression_perceived_worst.append(jnp.max(region_visibility[:, None] * unpolarized))
        return (reflectance, jnp.stack(suppression_worst),
                jnp.stack(suppression_perceived_worst))

    evaluate_batch = jax.jit(jax.vmap(evaluate_one))
    sample_rmse = []
    sample_max_error = []
    sample_spec_max_error = []
    sample_weighted_rmse = []
    sample_p_max = []
    sample_luminance_error = []
    sample_delta_xy = []
    color_matrix = _display_color_matrix(result.wavelengths_nm)
    sample_suppression_worst = []
    sample_suppression_perceived_worst = []
    for start in range(0, TOLERANCE_VALIDATION_SAMPLES,
                       TOLERANCE_VALIDATION_BATCH_SIZE):
        stop = min(start + TOLERANCE_VALIDATION_BATCH_SIZE,
                   TOLERANCE_VALIDATION_SAMPLES)
        reflectance, suppression_worst, suppression_perceived_worst = evaluate_batch(
            jnp.asarray(thickness_samples[start:stop]),
            jnp.asarray(index_samples[start:stop]))
        reflectance = np.asarray(reflectance)
        sample_suppression_worst.append(np.asarray(suppression_worst))
        sample_suppression_perceived_worst.append(np.asarray(suppression_perceived_worst))
        s_error = reflectance[..., 0] - target[None, :, :]
        sample_rmse.append(np.sqrt(np.mean(np.square(s_error), axis=(1, 2))))
        sample_max_error.append(np.max(np.abs(s_error), axis=(1, 2)))
        sample_spec_max_error.append(np.max(np.abs(s_error[:, spec_mask]), axis=(1, 2)))
        sample_weighted_rmse.append(np.sqrt(
            np.mean(np.square(s_error), axis=2) @ spectrum_weights / spectrum_weights.sum()))
        sample_p_max.append(np.max(reflectance[..., 1], axis=(1, 2)))
        luminance_error, delta_xy = display_spec_errors(reflectance[..., 0], target,
                                                        color_matrix)
        sample_luminance_error.append(np.max(np.abs(luminance_error), axis=-1))
        sample_delta_xy.append(np.max(delta_xy, axis=-1))

    sample_rmse = np.concatenate(sample_rmse)
    sample_max_error = np.concatenate(sample_max_error)
    sample_spec_max_error = np.concatenate(sample_spec_max_error)
    sample_weighted_rmse = np.concatenate(sample_weighted_rmse)
    sample_p_max = np.concatenate(sample_p_max)
    sample_luminance_error = np.concatenate(sample_luminance_error)
    sample_delta_xy = np.concatenate(sample_delta_xy)
    sample_passes = ((sample_luminance_error <= TOLERANCE_MAX_LUMINANCE_ERROR)
                     & (sample_delta_xy <= TOLERANCE_MAX_DELTA_XY))
    sample_suppression_worst = np.concatenate(sample_suppression_worst)
    sample_suppression_perceived_worst = np.concatenate(sample_suppression_perceived_worst)
    percentiles = [50, 90, 95, 99, 100]

    return {
        "samples": TOLERANCE_VALIDATION_SAMPLES,
        "sampling": "scrambled Sobol",
        "seed": seed,
        "thickness_error_distribution": "uniform bounded",
        "thickness_tolerance": COATING_MATERIALS.describe_thickness_tolerance(),
        "thickness_plus_minus_nm": COATING_MATERIALS.thickness_tolerance_nm,
        "thickness_plus_minus_fraction": COATING_MATERIALS.thickness_tolerance_fraction,
        "per_layer_thickness_plus_minus_nm": thickness_limits_nm.tolist(),
        "index_error_distribution": "Gaussian",
        "index_sigma": (COATING_MATERIALS.index_tolerance
                        if COATING_MATERIALS.is_tunable else None),
        "spec": (f"reflected panel light within ±{100 * TOLERANCE_MAX_LUMINANCE_ERROR:g}% luminance and Δxy ≤ {TOLERANCE_MAX_DELTA_XY:g} of target at every design angle"),
        "max_luminance_error_limit": TOLERANCE_MAX_LUMINANCE_ERROR,
        "max_delta_xy_limit": TOLERANCE_MAX_DELTA_XY,
        "yield_fraction": float(np.mean(sample_passes)),
        "yield_fraction_luminance_only": float(np.mean(
            sample_luminance_error <= TOLERANCE_MAX_LUMINANCE_ERROR)),
        "yield_fraction_color_only": float(np.mean(sample_delta_xy <= TOLERANCE_MAX_DELTA_XY)),
        "luminance_max_relative_error_percentiles": {
            str(p): float(np.percentile(sample_luminance_error, p)) for p in percentiles
        },
        "delta_xy_max_percentiles": {
            str(p): float(np.percentile(sample_delta_xy, p)) for p in percentiles
        },
        # Former spec (worst single |Rs − target| ≤ TOLERANCE_MAX_RS_ERROR), for reference.
        "max_rs_error_limit": TOLERANCE_MAX_RS_ERROR,
        "spec_wavelengths": TOLERANCE_SPEC_WAVELENGTHS,
        "spec_num_wavelengths": int(spec_mask.sum()),
        "yield_fraction_max_rs_error": float(np.mean(
            sample_spec_max_error <= TOLERANCE_MAX_RS_ERROR)),
        "yield_fraction_all_wavelengths": float(np.mean(
            sample_max_error <= TOLERANCE_MAX_RS_ERROR)),
        "rs_rmse_percentiles": {
            str(p): float(np.percentile(sample_rmse, p)) for p in percentiles
        },
        "rs_max_abs_error_percentiles": {
            str(p): float(np.percentile(sample_max_error, p)) for p in percentiles
        },
        "rs_spec_max_abs_error_percentiles": {
            str(p): float(np.percentile(sample_spec_max_error, p)) for p in percentiles
        },
        "rs_projector_weighted_rmse_percentiles": {
            str(p): float(np.percentile(sample_weighted_rmse, p)) for p in percentiles
        },
        "rp_max_percentiles": {
            str(p): float(np.percentile(sample_p_max, p)) for p in percentiles
        },
        "suppression_band_nm": list(SUPPRESSION_BAND_NM),
        "suppression_worst_unpolarized_percentiles": {
            region["name"]: {
                str(p): float(np.percentile(sample_suppression_worst[:, region_idx], p))
                for p in percentiles}
            for region_idx, region in enumerate(SUPPRESSION_REGIONS)
        },
        "suppression_perceived_worst_percentiles": {
            region["name"]: {
                str(p): float(np.percentile(
                    sample_suppression_perceived_worst[:, region_idx], p))
                for p in percentiles}
            for region_idx, region in enumerate(SUPPRESSION_REGIONS)
        },
    }


def _deposition_to_dict(film_layers) -> dict:
    """Explicit layer ordering for the coater.

    Atlas orders films from the incident medium toward the substrate, so
    ``layers[0]`` is the film the design light meets first and ``layers[-1]``
    touches the substrate. Coating grows *on* the substrate, so deposition runs
    in reverse: ``layers[-1]`` is deposited first.
    """
    is_lossless = all(float(layer.index_at(REFERENCE_WAVELENGTH_NM).imag) == 0.0
                      for layer in film_layers)
    deposition_sequence = [
        {"step": step,
         "layer_index": layer_index,
         "material": film_layers[layer_index].material.name,
         "thickness_nm": float(film_layers[layer_index].thickness)}
        for step, layer_index in enumerate(reversed(range(len(film_layers))))
    ]
    return {
        "layer_order": ("layers[0] faces the incident medium (first film the "
                        "design light hits); layers[-1] touches the substrate"),
        "deposition_order": ("deposited on the substrate starting from "
                             "layers[-1] and ending with layers[0]"),
        # Lossless films between identical glass give the same R/T from either
        # side, so which physical face meets the projector does not matter.
        "orientation_sensitive": not is_lossless,
        "deposition_sequence": deposition_sequence,
    }


def _result_to_dict(result) -> dict:
    return {
        "merit": float(result.merit),
        "start": result.start,
        "seed": result.seed,
        "multi_start": result.multi_start,
        "seed_loop": getattr(result, "seed_loop", None),
        "yield_polish": getattr(result, "yield_polish", None),
        "selected_stage": result.selected_stage,
        "basin_merit": result.basin_merit,
        "polish_merit": result.polish_merit,
        "nominal_merit": (None if result.nominal_merit is None
                          else float(result.nominal_merit)),
        "converged": bool(result.converged),
        "num_films": len(result.film_layers),
        "incident_medium": result.layers[0].material.name,
        "substrate": result.layers[-1].material.name,
        "layers": [_layer_to_dict(layer) for layer in result.film_layers],
        "deposition": _deposition_to_dict(result.film_layers),
        "achieved_reflectance": {
            "wavelengths_nm": np.asarray(result.wavelengths_nm).tolist(),
            "angles_deg": np.asarray(result.angles_deg).tolist(),
            "values": np.asarray(result.reflectance).tolist(),   # Rs legacy key
            "s_values": np.asarray(result.reflectance).tolist(),
            "p_values": np.asarray(result.p_reflectance).tolist(),
        },
        "achieved_transmittance": {
            "s_values": np.asarray(result.s_transmittance).tolist(),
            "p_values": np.asarray(result.p_transmittance).tolist(),
        },
        "validation": _validation_metrics(result),
        "tolerance_validation": result.tolerance_validation,
        "stages": result.stages,
        "regions": [region.to_dict() for region in result.regions],
        "angular": {
            "metrics": result.angular["metrics"],
            **({"maps": {
                "wavelengths_nm": ANGULAR_WAVELENGTHS_NM.tolist(),
                "angles_deg": ANGULAR_ANGLES_DEG.tolist(),
                **{f"R_{polarization}": values.tolist()
                   for polarization, values in result.angular["maps"].items()},
            }} if SAVE_ANGULAR_MAPS else {}),
        },
    }


# ── Run ──────────────────────────────────────────────────────────────────────

def main():
    # Shared setup; the seed-loop workers build the same context themselves.
    context = _design_context()
    report_dir, mirrors, num_mirrors = context.report_dir, context.mirrors, context.num_mirrors
    curve_mode, size_wh_mm = context.curve_mode, context.size_wh_mm
    mirror_normal, source_optimizer = context.mirror_normal, context.source_optimizer

    indices = (list(range(num_mirrors)) if MIRROR_INDICES is None
               else MIRROR_INDICES)
    invalid_indices = [index for index in indices
                       if index < 0 or index >= num_mirrors]
    if invalid_indices:
        raise ValueError(
            f"MIRROR_INDICES contains invalid entries {invalid_indices}; "
            f"valid range is 0..{num_mirrors - 1}")

    glass = GLASS
    # Geometry / spectrum shared by the whole stack (mirrors share one normal).
    glass_index = context.glass_index
    aoi_min, aoi_max, aoi_on_axis = context.aoi_min, context.aoi_max, context.aoi_on_axis
    fov_ray_angles, aoi_design = context.fov_ray_angles, context.aoi_design
    high_index, low_index = context.high_index, context.low_index
    seed_thickness_high = context.seed_thickness_high
    seed_thickness_low = context.seed_thickness_low
    band, bands, sampling = context.band, context.bands, context.sampling
    num_display_wavelengths = len(sampling.get("wavelength_points", ())) or NUM_WAVELENGTHS

    print("── Perseus mirror stack → Atlas coatings ──")
    print(f"source report : {report_dir}  (pupil-optimizer mode: {curve_mode})")
    print(f"designing     : {len(indices)} of {num_mirrors} mirrors  "
          f"(size {size_wh_mm[0]:.1f} × {size_wh_mm[1]:.2f} mm each)")
    print(f"glass         : {glass.name}, n({REFERENCE_WAVELENGTH_NM:.0f}nm)={glass_index:.4f} "
          f"(medium = substrate; mirror index-matched in glass)")
    print(f"AOI in glass  : on-axis {aoi_on_axis:.1f}°, range {aoi_min:.1f}°–{aoi_max:.1f}°")
    angle_grid = np.linspace(aoi_min, aoi_max, NUM_ANGLES)
    print("  ray AOI over FOV (deg): "
          + ", ".join(f"{a:.2f}" for a in fov_ray_angles))
    print(f"  Atlas design angles ({NUM_ANGLES} samples, deg): "
          + ", ".join(f"{a:.2f}" for a in angle_grid))
    print(f"seed stack    : {NUM_SEED_FILMS} films ({NUM_SEED_FILMS // 2} H/L pairs), "
          f"{COATING_MATERIALS.high_index_material.name}/"
          f"{COATING_MATERIALS.low_index_material.name} ('{COATING_MATERIALS.name}'"
          f"{', tunable index' if COATING_MATERIALS.is_tunable else ''}), "
          f"thin H={seed_thickness_high:.0f}nm, "
          f"L=QWOT@{aoi_design:.0f}° {seed_thickness_low:.0f}nm"
          + (f" + fixed {BONDING_FILM['thickness_nm']:g} nm "
             f"{CoatingMaterials._resolve(BONDING_FILM['material_path']).name} bonding film "
             "(faces the incident medium)" if BONDING_FILM is not None else ""))
    print(f"display λ     : {DISPLAY_WAVELENGTHS} — "
          + (", ".join(f"{start:.0f}–{end:.0f} nm" for start, end in bands)
             if DISPLAY_WAVELENGTHS == "led_bands" else f"{band[0]:.0f}–{band[1]:.0f} nm")
          + f" ({num_display_wavelengths} samples, projector-weighted); "
            "Rp not optimized")
    print("suppression   : " + ", ".join(
        f"{region['angles_deg'][0]:.0f}–{region['angles_deg'][1]:.0f}°"
        for region in SUPPRESSION_REGIONS)
          + (" (monitored only: " + ", ".join(
              f"{region['angles_deg'][0]:.0f}–{region['angles_deg'][1]:.0f}°"
              for region in MONITORED_REGIONS) + ")" if MONITORED_REGIONS else "")
          + f", unpolarized, {SUPPRESSION_BAND_NM[0]:.0f}–{SUPPRESSION_BAND_NM[1]:.0f} nm "
            f"({SUPPRESSION_SPECTRAL_WEIGHTING} weighting"
          + (f", floor {SUPPRESSION_VISIBILITY_FLOOR:g}"
             if SUPPRESSION_SPECTRAL_WEIGHTING == "sun_eye" else "")
          + f"), weight {SUPPRESSION_WEIGHT:g} "
            f"(ramp {', '.join(f'{w:g}' for w in SUPPRESSION_WEIGHT_RAMP)})")
    print(f"budget/mirror : basin_hopping {BH_MAX_ITERATIONS}×{BH_LOCAL_MAXITER} "
          f"(ftol {BH_LOCAL_TOL:g}) display-only"
          f"{' (robust)' if ROBUST_BASIN_HOPPING else ' (nominal)'} step {BH_STEPSIZE:g}, "
          f"{len(SUPPRESSION_WEIGHT_RAMP) + 1}×{RAMP_HOPS} ramp hops step {RAMP_STEPSIZE:g}, "
          f"T={BH_TEMPERATURE:g}, robust lbfgs polish {POLISH_MAX_ITERATIONS} "
          f"({ROBUST_OPTIMIZATION_SAMPLES} samples)")
    print("multi-start   : "
          + (f"{MULTI_START_COUNT} screened starts ({SCREEN_DISPLAY_HOPS} display + "
             f"{SCREEN_RAMP_HOPS}/stage hops), best {MULTI_START_REFINE} refined "
             f"({REFINE_HOPS} hops + polish); hop seed {BH_SEED}+start"
             if MULTI_START_COUNT > 1 else f"off (hop seed {BH_SEED})"))
    print("seed loop     : "
          + (f"{SEED_LOOP_COUNT} independent starts per mirror (start 0 = previous best "
             f"from {PREVIOUS_DESIGN_JSON}), lowest yield-aware score wins; replaces "
             "multi-start and warm start" if SEED_LOOP_COUNT > 1 else "off"))
    print("yield polish  : "
          + (f"robust merit + {YIELD_WEIGHT:g} · expected spec excess over {YIELD_SAMPLES} "
             f"builds (softplus hinge {100 * YIELD_HINGE_WIDTH:g}%), L-BFGS-B "
             f"≤{YIELD_POLISH_MAX_ITERATIONS} it" if YIELD_POLISH else "off (score only)")
          + (f"; in the final search stage with {YIELD_SEARCH_SAMPLES} builds"
             if YIELD_IN_SEARCH else ""))
    print("warm start    : "
          + (f"from previous mirror, {WARM_START_HOPS} final-weight hops"
             + (" (+ fresh run, keep better)" if WARM_START_COMPARE_FRESH else "")
             if WARM_START_FROM_PREVIOUS else "off (every mirror fresh)"))
    print(f"thickness tol : {COATING_MATERIALS.describe_thickness_tolerance()} "
          f"({COATING_MATERIALS.name}); robust polish σ = limit/{ATLAS_TOLERANCE_SIGMA_DIVISOR:g}, "
          f"Monte Carlo uniform within ±limit")
    print("display spec  : " + f"reflected panel light within ±{100 * TOLERANCE_MAX_LUMINANCE_ERROR:g}% luminance and Δxy ≤ {TOLERANCE_MAX_DELTA_XY:g} of target at every design angle" + " "
          f"(max |Rs−target| ≤ {100 * TOLERANCE_MAX_RS_ERROR:.1f}pp on "
          f"{TOLERANCE_SPEC_WAVELENGTHS} wavelengths reported for reference)\n")

    out_dir = Path(example_output_dir(__file__, root=OUTPUT_ROOT))

    mirror_records = []
    previous_layers, previous_index = None, None
    run_start = time.perf_counter()
    seed_loop_results = (seed_loop_design_mirrors(indices, context)
                         if SEED_LOOP_COUNT > 1 else None)
    for design_position, mirror_index in enumerate(indices):
        _, wavelengths_nm, reflectance = mirrors[mirror_index]
        print(f"[{design_position + 1}/{len(indices)}] mirror {mirror_index}: "
              f"target R {reflectance.min():.3f}..{reflectance.max():.3f}")
        print("    target R(λ): " + "  ".join(
            f"{int(wl)}nm={r:.3f}"
            for wl, r in _sample_curve_for_print(wavelengths_nm, reflectance)))
        warm_layers = (previous_layers if WARM_START_FROM_PREVIOUS
                       and seed_loop_results is None else None)
        if warm_layers is not None:
            print(f"    warm start from mirror {previous_index}'s design", flush=True)
        if seed_loop_results is not None:
            result = seed_loop_results[mirror_index]
        elif warm_layers is None and MULTI_START_COUNT > 1:
            result = multi_start_design_mirror(
                mirror_index, wavelengths_nm, reflectance, (aoi_min, aoi_max),
                band, sampling, glass, seed_thickness_high, seed_thickness_low)
        else:
            result = design_mirror(
                mirror_index, wavelengths_nm, reflectance, (aoi_min, aoi_max),
                band, sampling, glass, seed_thickness_high, seed_thickness_low,
                initial_layers=warm_layers)
        if warm_layers is not None and WARM_START_COMPARE_FRESH:
            fresh_result = design_mirror(
                mirror_index, wavelengths_nm, reflectance, (aoi_min, aoi_max),
                band, sampling, glass, seed_thickness_high, seed_thickness_low)
            # Both merits are robust-polish merits, so they are comparable.
            print(f"    warm {result.merit:.4e} vs fresh {fresh_result.merit:.4e} → keep "
                  f"{'fresh' if fresh_result.merit < result.merit else 'warm'}", flush=True)
            if fresh_result.merit < result.merit:
                result = fresh_result
        if seed_loop_results is None:
            result = yield_polish(result, build_mirror_target(
                wavelengths_nm, reflectance, (aoi_min, aoi_max), band, sampling,
                SUPPRESSION_WEIGHT), mirror_index)
        if result.yield_polish is not None and result.yield_polish["iterations"]:
            before, after = result.yield_polish["before"], result.yield_polish["after"]
            print(f"    yield polish: score {before['score']:.4e} → {after['score']:.4e}, "
                  f"robust merit {before['robust_merit']:.4e} → {after['robust_merit']:.4e}, "
                  f"expected excess {before['expected_excess']:.2f} → "
                  f"{after['expected_excess']:.2f} (spec units), sample yield "
                  f"{before['sample_yield']:.1%} → {after['sample_yield']:.1%}"
                  + ("" if result.yield_polish["improved"] else " (no improvement, kept)"),
                  flush=True)
        previous_layers, previous_index = result.layers, mirror_index
        result.angular = angular_report(result, (aoi_min, aoi_max), bands)
        first_stage, final_stage = result.stages[0], result.stages[-1]
        print(f"    best score: {result.merit:.4e} ({result.start} start, {result.selected_stage}; "
              f"'{first_stage['stage']}' basin best {first_stage['merit']:.4e}, "
              f"final-weight basin best {final_stage['merit']:.4e}, "
              f"robust polish {result.polish_merit:.4e})", flush=True)
        validation = _validation_metrics(result)
        print(f"    → merit {result.merit:.4e}, {len(result.film_layers)} films, "
              f"Rs RMSE={validation['s_target_rmse']:.4e}, "
              f"worst={validation['s_target_max_abs_error']:.4e}, "
              f"Rp mean/max={validation['p_mean_reflectance']:.4f}/"
              f"{validation['p_max_reflectance']:.4f}")
        _print_angular_summary(result.angular["metrics"])
        print(f"    tolerance validation: {TOLERANCE_VALIDATION_SAMPLES} samples")
        result.tolerance_validation = validate_manufacturing_tolerance(
            result, seed=TOLERANCE_RANDOM_SEED + mirror_index, band_nm=band)
        print(f"    nominal display error: luminance "
              f"{100 * validation['luminance_max_relative_error']:.1f}% "
              f"(spec ±{100 * TOLERANCE_MAX_LUMINANCE_ERROR:g}%), white Δxy "
              f"{validation['delta_xy_max']:.4f} (spec ≤ {TOLERANCE_MAX_DELTA_XY:g}), "
              f"max {100 * validation['s_spec_max_abs_error']:.2f}pp "
              f"({TOLERANCE_SPEC_WAVELENGTHS} wavelengths; "
              f"{100 * validation['s_target_max_abs_error']:.2f}pp incl. margins), "
              f"projector-weighted RMS {100 * validation['s_projector_weighted_rmse']:.2f}pp")
        print(f"    → tolerance yield="
              f"{result.tolerance_validation['yield_fraction']:.1%} "
              f"at luminance ±{100 * TOLERANCE_MAX_LUMINANCE_ERROR:g}% and Δxy ≤ "
              f"{TOLERANCE_MAX_DELTA_XY:g} (luminance only "
              f"{result.tolerance_validation['yield_fraction_luminance_only']:.1%}, color only "
              f"{result.tolerance_validation['yield_fraction_color_only']:.1%}; "
              f"former max |Rs-target| ≤ {TOLERANCE_MAX_RS_ERROR:.3f} spec: "
              f"{result.tolerance_validation['yield_fraction_max_rs_error']:.1%}); "
              f"suppression worst R "
              f"median / 95th percentile: "
              + ", ".join(f"{name} {100 * values['50']:.2f}% / {100 * values['95']:.2f}%"
                          for name, values in result.tolerance_validation[
                              "suppression_worst_unpolarized_percentiles"].items())
              + "; perceived: "
              + ", ".join(f"{name} {100 * values['50']:.2f}% / {100 * values['95']:.2f}%"
                          for name, values in result.tolerance_validation[
                              "suppression_perceived_worst_percentiles"].items()))

        if SAVE_PER_MIRROR_PLOTS:
            save_mirror_plot_html(
                result, result.angular, (aoi_min, aoi_max),
                out_dir / f"coating_mirror_{mirror_index}.html",
                config_text=(f"Perseus mirror #{mirror_index}/{num_mirrors}\n"
                             f"AOI {aoi_min:.1f}–{aoi_max:.1f}°  merit {result.merit:.3e}"))

        mirror_records.append({
            "index": mirror_index,
            "target_reflectance": {
                "wavelengths_nm": wavelengths_nm.tolist(),
                "values": reflectance.tolist(),
            },
            "result": _result_to_dict(result),
        })

    elapsed = time.perf_counter() - run_start

    design = {
        "generated_utc": datetime.now(UTC).isoformat(),
        "source_report": str(report_dir),
        "wall_time_s": round(elapsed, 1),
        "system": {
            "num_mirrors": num_mirrors,
            "designed_mirrors": indices,
            "pupil_optimizer_mode": curve_mode,
            "mirror_size_mm": {"width": size_wh_mm[0], "height": size_wh_mm[1]},
            "mirror_normal": np.asarray(mirror_normal).tolist(),
            "glass": {
                "name": glass.name,
                "reference_wavelength_nm": REFERENCE_WAVELENGTH_NM,
                "index": glass_index,
            },
            "angle_of_incidence_deg": {
                "on_axis": aoi_on_axis, "min": aoi_min, "max": aoi_max,
            },
            "wavelength_range_nm": list(band),
            "projector": {
                "name": "PlayNitride broadband white",
                "position_mm": (np.asarray(PERSEUS_LIGHT_POSITION) / mm).tolist(),
                "direction": np.asarray(PERSEUS_PROJECTOR_DIRECTION).tolist(),
            },
            "source_pupil_optimizer": source_optimizer,
        },
        "design_params": {
            "polarization": POLARIZATION,
            "display_wavelengths": DISPLAY_WAVELENGTHS,
            "display_wavelength_bands_nm": bands,
            "num_wavelengths": num_display_wavelengths,
            "num_angles": NUM_ANGLES,
            "fit_weights": "0.2 + 0.8·radiance/peak (projector-spectrum weighted)",
            "angular_suppression": {
                "display_rp": {"optimized": False},
                "regions": [dict(name=region["name"], angles_deg=list(region["angles_deg"]),
                                 num_angles=region["num_angles"],
                                 polarization=region.get("polarization", "both"),
                                 wavelengths_nm=list(SUPPRESSION_BAND_NM),
                                 num_wavelengths=SUPPRESSION_NUM_WAVELENGTHS,
                                 spectral_weighting=SUPPRESSION_SPECTRAL_WEIGHTING,
                                 visibility_floor=SUPPRESSION_VISIBILITY_FLOOR,
                                 goal="at_most 0", aggregate=SUPPRESSION_AGGREGATE)
                            for region in SUPPRESSION_REGIONS],
                "monitored_regions": [dict(name=region["name"],
                                           angles_deg=list(region["angles_deg"]),
                                           optimized=False)
                                      for region in MONITORED_REGIONS],
                "weight": SUPPRESSION_WEIGHT,
                "weight_ramp": list(SUPPRESSION_WEIGHT_RAMP),
                "ramp_hops": RAMP_HOPS,
                "robust_basin_hopping": ROBUST_BASIN_HOPPING,
                "angular_report_grid": {
                    "wavelengths_nm": [float(ANGULAR_WAVELENGTHS_NM[0]),
                                       float(ANGULAR_WAVELENGTHS_NM[-1]),
                                       len(ANGULAR_WAVELENGTHS_NM)],
                    "angles_deg": [float(ANGULAR_ANGLES_DEG[0]),
                                   float(ANGULAR_ANGLES_DEG[-1]), len(ANGULAR_ANGLES_DEG)]},
            },
            "materials": {
                "medium_substrate": glass.name,
                "high_index": COATING_MATERIALS.high_index_material.name,
                "high_n_at_reference": high_index,
                "low_index": COATING_MATERIALS.low_index_material.name,
                "low_n_at_reference": low_index,
                **COATING_MATERIALS.describe(),
            },
            "seed": {
                "num_films": NUM_SEED_FILMS,
                "bonding_film": (dict(
                    material=CoatingMaterials._resolve(BONDING_FILM["material_path"]).name,
                    thickness_nm=BONDING_FILM["thickness_nm"], optimized=False,
                    position="layers[0], faces the incident medium, deposited last")
                    if BONDING_FILM is not None else None),
                "n_high": high_index, "n_low": low_index,
                "thickness_high_nm": seed_thickness_high,
                "thickness_low_nm": seed_thickness_low,
                "design_aoi_deg": aoi_design,
            },
            "thickness_bounds_nm": list(THICKNESS_BOUNDS_NM),
            "tolerances": {
                "thickness_tolerance": COATING_MATERIALS.describe_thickness_tolerance(),
                "thickness_plus_minus_nm": COATING_MATERIALS.thickness_tolerance_nm,
                "thickness_plus_minus_fraction": COATING_MATERIALS.thickness_tolerance_fraction,
                "atlas_sigma_definition": (
                    f"the per-layer hard limit / {ATLAS_TOLERANCE_SIGMA_DIVISOR:g}"),
                "n_sigma": (COATING_MATERIALS.index_tolerance
                            if COATING_MATERIALS.is_tunable else None),
                "robust_optimization_samples": ROBUST_OPTIMIZATION_SAMPLES,
                "validation_samples": TOLERANCE_VALIDATION_SAMPLES,
                "validation_sampling": "scrambled Sobol",
                "validation_max_luminance_error": TOLERANCE_MAX_LUMINANCE_ERROR,
                "validation_max_delta_xy": TOLERANCE_MAX_DELTA_XY,
                "validation_max_rs_error": TOLERANCE_MAX_RS_ERROR,
            },
            "basin_hopping": {
                "max_iterations": BH_MAX_ITERATIONS,
                "local_maxiter": BH_LOCAL_MAXITER,
                "local_tol": BH_LOCAL_TOL,
                "stepsize": BH_STEPSIZE, "ramp_stepsize": RAMP_STEPSIZE,
                "temperature": BH_TEMPERATURE,
            },
            "polish": {"method": "lbfgs", "max_iterations": POLISH_MAX_ITERATIONS,
                       "robust_samples": ROBUST_OPTIMIZATION_SAMPLES},
            "bh_seed": BH_SEED,
            "multi_start": {"count": MULTI_START_COUNT, "refine": MULTI_START_REFINE,
                            "screen_display_hops": SCREEN_DISPLAY_HOPS,
                            "screen_ramp_hops": SCREEN_RAMP_HOPS,
                            "refine_hops": REFINE_HOPS,
                            "random_seed_high_nm": list(RANDOM_SEED_HIGH_NM),
                            "random_seed_low_nm": list(RANDOM_SEED_LOW_NM)},
            "seed_loop": {"count": SEED_LOOP_COUNT,
                          "previous_design": PREVIOUS_DESIGN_JSON,
                          "selection": "lowest yield-aware score (robust merit + yield term)"},
            "yield_polish": {"enabled": YIELD_POLISH, "weight": YIELD_WEIGHT,
                             "in_search": YIELD_IN_SEARCH,
                             "search_samples": YIELD_SEARCH_SAMPLES,
                             "samples": YIELD_SAMPLES, "hinge_width": YIELD_HINGE_WIDTH,
                             "term": "mean softplus hinge of max |Rs − target| − limit",
                             "max_iterations": YIELD_POLISH_MAX_ITERATIONS,
                             "random_seed": YIELD_RANDOM_SEED,
                             "distribution": "uniform within the ± thickness limit (Sobol)"},
            "warm_start": {"from_previous": WARM_START_FROM_PREVIOUS and SEED_LOOP_COUNT <= 1,
                           "hops": WARM_START_HOPS,
                           "compare_fresh": WARM_START_COMPARE_FRESH,
                           "order": indices},
            "display_spec": {"criterion": "luminance_and_white_point",
                             "max_luminance_error": TOLERANCE_MAX_LUMINANCE_ERROR,
                             "max_delta_xy": TOLERANCE_MAX_DELTA_XY,
                             "weighting": "projector radiance × CIE 1931",
                             "max_rs_error": TOLERANCE_MAX_RS_ERROR,
                             "wavelengths": TOLERANCE_SPEC_WAVELENGTHS,
                             "emission_threshold": EMISSION_THRESHOLD,
                             "band_margin_nm": BAND_MARGIN_NM},
        },
        "mirrors": mirror_records,
    }

    design_path = out_dir / "coating_design.json"
    design_path.write_text(json.dumps(design, indent=2, default=float))

    print(f"\n── Done ({elapsed:.0f}s) ──")
    region_names = [region["name"] for region in SUPPRESSION_REGIONS + MONITORED_REGIONS]
    print(f"{'mirror':>6}  {'films':>5}  {'merit':>11}  {'target R':>12}  "
          f"{'display Rs':>13}  {'Rp max':>6}  "
          + "  ".join(f"{name + ' worst':>21}" for name in region_names)
          + "  ".join(f"  {name + ' perceived':>25}" for name in region_names)
          + f"  {'seen ghost':>10}  {'ghost Δxy':>9}  {'yield':>6}")
    for record in mirror_records:
        target_values = record["target_reflectance"]["values"]
        metrics = record["result"]["angular"]["metrics"]
        rs_low, rs_high = metrics["display"]["rs_weighted_range"]
        print(f"{record['index']:>6}  {record['result']['num_films']:>5}  "
              f"{record['result']['merit']:>11.3e}  "
              f"{min(target_values):.3f}..{max(target_values):.3f}  "
              f"{100 * rs_low:5.2f}–{100 * rs_high:5.2f}%  "
              f"{100 * metrics['display']['rp_max']:5.2f}%  "
              + "  ".join(f"{100 * metrics['regions'][name]['worst_unpolarized']:20.2f}%"
                          for name in region_names)
              + "  ".join(f"  {100 * metrics['regions'][name]['perceived_worst']:24.2f}%"
                          for name in region_names)
              + f"  {100 * metrics['perceived_ghost']['mean']:9.3f}%"
              + f"  {metrics['perceived_ghost']['delta_xy']:8.3f}"
              + ("⚠" if metrics["perceived_ghost"]["colored"] else " ")
              + f"  {record['result']['tolerance_validation']['yield_fraction']:6.1%}")
    print(f"\nSaved consolidated design: {design_path}")
    if SAVE_PER_MIRROR_PLOTS:
        print(f"Per-mirror plots:          {out_dir}/coating_mirror_*.html")


if __name__ == "__main__":
    main()
