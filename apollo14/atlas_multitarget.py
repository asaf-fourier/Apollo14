"""Multi-region coating targets for the Atlas version used by Apollo14.

Apollo14's coating-design example optimizes several optical requirements at
once: match the display's s-polarized reflectance, limit p-polarized display
reflection, and suppress unpolarized reflection in two off-axis regions.  The
Atlas checkout paired with this repository predates its ``MultiTarget`` API,
so this module supplies that small extension using Atlas's public stack and
optimizer types.

The adapter can be removed once Apollo14's Atlas dependency provides
``MultiTarget``, the extended ``Target`` fields, and ``compute_rt_polarized``.
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
import numpy as np
from atlas import Layer
from atlas.core.merit import ParamLayout, generate_perturbations
from atlas.core.stack import Stack
from atlas.core.tmm import (
    _precompute_fixed_nk_data,
    compute_reflectance,
    compute_rt,
)
from atlas.optimizers.basin_hopping import BasinHoppingOptimizer
from atlas.optimizers.lbfgs import LBFGSOptimizer
from atlas.results import OptimizationResult
from jax import Array
from jax.scipy.special import logsumexp

_VALID_POLARIZATIONS = {"s", "p", "both"}
_VALID_GOALS = {"match", "at_most"}
_VALID_AGGREGATES = {"mean", "soft_max"}
_SOFT_MAX_SHARPNESS = 40.0


@dataclass
class Target:
    """One wavelength/angle region in a coating optimization objective.

    ``wavelengths`` creates an evenly sampled interval.  Alternatively,
    ``wavelength_points`` accepts an explicit, nonuniform grid such as the
    projector's emitting bands.  ``goal="match"`` minimizes squared error;
    ``goal="at_most"`` penalizes only reflectance above the requested curve.
    """

    wavelengths: tuple[float, float] | None = None
    angles: tuple[float, float] = (0.0, 0.0)
    reflectance: Callable[[float], float] | Mapping[str, Sequence[float]] | float | None = None
    polarization: str = "both"
    num_wavelengths: int = 100
    num_angles: int = 10
    weights: Sequence[float] | None = None
    wavelength_points: Sequence[float] | None = None
    goal: str = "match"
    aggregate: str = "mean"
    weight: float = 1.0
    name: str = "target"

    _wavelength_array: Array = field(init=False, repr=False)
    _angle_array: Array = field(init=False, repr=False)
    _target_reflectance: Array = field(init=False, repr=False)
    _weights_array: Array = field(init=False, repr=False)

    def __post_init__(self) -> None:
        if self.polarization not in _VALID_POLARIZATIONS:
            raise ValueError(
                f"polarization must be one of {sorted(_VALID_POLARIZATIONS)}, "
                f"got {self.polarization!r}"
            )
        if self.goal not in _VALID_GOALS:
            raise ValueError(f"goal must be one of {sorted(_VALID_GOALS)}, got {self.goal!r}")
        if self.aggregate not in _VALID_AGGREGATES:
            raise ValueError(
                f"aggregate must be one of {sorted(_VALID_AGGREGATES)}, "
                f"got {self.aggregate!r}"
            )
        if not math.isfinite(self.weight) or self.weight < 0.0:
            raise ValueError(f"weight must be a finite non-negative number, got {self.weight}")
        if not self.name:
            raise ValueError("name must not be empty")

        wavelength_nm = self._build_wavelength_grid()
        self._wavelength_array = jnp.asarray(wavelength_nm) * 1e-9

        angle_min, angle_max = (float(value) for value in self.angles)
        if angle_min > angle_max:
            raise ValueError(f"angles must satisfy min <= max, got {self.angles}")
        if self.num_angles < 1:
            raise ValueError(f"num_angles must be positive, got {self.num_angles}")
        if angle_min == angle_max:
            self._angle_array = jnp.asarray([jnp.deg2rad(angle_min)])
        else:
            self._angle_array = jnp.linspace(
                jnp.deg2rad(angle_min), jnp.deg2rad(angle_max), self.num_angles
            )

        self._target_reflectance = self._build_reflectance(wavelength_nm)
        target_min = float(jnp.min(self._target_reflectance))
        target_max = float(jnp.max(self._target_reflectance))
        if target_min < -1e-6 or target_max > 1.0 + 1e-6:
            warnings.warn(
                f"Target {self.name!r} has reflectance outside [0, 1] "
                f"(min={target_min:.3f}, max={target_max:.3f})",
                stacklevel=2,
            )

        if self.weights is None:
            self._weights_array = jnp.ones(len(wavelength_nm))
        else:
            weights = np.asarray(self.weights, dtype=float)
            if weights.ndim != 1 or len(weights) != len(wavelength_nm):
                raise ValueError(
                    f"weights for {self.name!r} must have length {len(wavelength_nm)}, "
                    f"got shape {weights.shape}"
                )
            if not np.all(np.isfinite(weights)) or np.any(weights < 0.0):
                raise ValueError("weights must contain finite non-negative values")
            self._weights_array = jnp.asarray(weights)

    def _build_wavelength_grid(self) -> np.ndarray:
        if self.wavelength_points is not None:
            if self.wavelengths is not None:
                raise ValueError("set either wavelengths or wavelength_points, not both")
            wavelength_nm = np.asarray(self.wavelength_points, dtype=float)
            if wavelength_nm.ndim != 1 or wavelength_nm.size == 0:
                raise ValueError("wavelength_points must be a non-empty one-dimensional sequence")
            if not np.all(np.isfinite(wavelength_nm)) or np.any(wavelength_nm <= 0.0):
                raise ValueError("wavelength_points must contain finite positive nanometres")
            if np.any(np.diff(wavelength_nm) <= 0.0):
                raise ValueError("wavelength_points must be strictly increasing")
            self.num_wavelengths = int(wavelength_nm.size)
            self.wavelengths = (float(wavelength_nm[0]), float(wavelength_nm[-1]))
            return wavelength_nm

        if self.wavelengths is None:
            raise ValueError("wavelengths or wavelength_points is required")
        wavelength_min, wavelength_max = (float(value) for value in self.wavelengths)
        if wavelength_min <= 0.0 or wavelength_min > wavelength_max:
            raise ValueError(
                "wavelengths must be positive nanometres with min <= max, "
                f"got {self.wavelengths}"
            )
        if self.num_wavelengths < 1:
            raise ValueError(f"num_wavelengths must be positive, got {self.num_wavelengths}")
        return np.linspace(wavelength_min, wavelength_max, self.num_wavelengths)

    def _build_reflectance(self, wavelength_nm: np.ndarray) -> Array:
        if callable(self.reflectance):
            values = np.asarray(
                [float(self.reflectance(float(wavelength))) for wavelength in wavelength_nm]
            )
        elif isinstance(self.reflectance, Mapping):
            values = np.interp(
                wavelength_nm,
                np.asarray(self.reflectance["wavelengths"], dtype=float),
                np.asarray(self.reflectance["values"], dtype=float),
            )
        elif np.isscalar(self.reflectance) and self.reflectance is not None:
            values = np.full(wavelength_nm.shape, float(self.reflectance))
        else:
            raise ValueError("reflectance must be a callable, mapping, or scalar")
        if not np.all(np.isfinite(values)):
            raise ValueError("reflectance must contain only finite values")
        return jnp.asarray(values)

    def get_wavelength_array(self) -> Array:
        """Return wavelength samples in metres."""
        return self._wavelength_array

    def get_angle_array(self) -> Array:
        """Return angle samples in radians."""
        return self._angle_array

    def get_target_reflectance(self) -> Array:
        """Return the requested reflectance at each wavelength."""
        return self._target_reflectance

    def get_weights(self) -> Array:
        """Return per-wavelength objective weights."""
        return self._weights_array


@dataclass
class MultiTarget:
    """A weighted collection of coating target regions."""

    regions: list[Target]

    def __post_init__(self) -> None:
        if not self.regions:
            raise ValueError("MultiTarget requires at least one region")
        if not all(isinstance(region, Target) for region in self.regions):
            raise TypeError("every MultiTarget region must be a Target")
        names = [region.name for region in self.regions]
        if len(set(names)) != len(names):
            raise ValueError(f"MultiTarget region names must be unique, got {names}")

    @property
    def primary(self) -> Target:
        """Region used for the result's main spectrum and angle grid."""
        return self.regions[0]


@dataclass(frozen=True)
class RegionResult:
    """Evaluation of one target region at an optimized design."""

    name: str
    goal: str
    aggregate: str
    weight: float
    merit: float
    worst_violation: float
    wavelengths_nm: Array
    angles_deg: Array
    target_reflectance: Array
    reflectance: Array

    def to_dict(self) -> dict:
        """Return a JSON-serializable region report."""
        return {
            "name": self.name,
            "goal": self.goal,
            "aggregate": self.aggregate,
            "weight": self.weight,
            "merit": self.merit,
            "weighted_merit": self.weight * self.merit,
            "worst_violation": self.worst_violation,
            "wavelengths_nm": np.asarray(self.wavelengths_nm).tolist(),
            "angles_deg": np.asarray(self.angles_deg).tolist(),
            "target_reflectance": np.asarray(self.target_reflectance).tolist(),
            "reflectance": np.asarray(self.reflectance).tolist(),
        }


def _regions(target: Target | MultiTarget) -> list[Target]:
    return target.regions if isinstance(target, MultiTarget) else [target]


def _primary(target: Target | MultiTarget) -> Target:
    return target.primary if isinstance(target, MultiTarget) else target


def _target_wavelength_bounds(target: Target | MultiTarget) -> tuple[float, float]:
    """Return the complete target wavelength interval in metres."""
    wavelength_arrays = [region.get_wavelength_array() for region in _regions(target)]
    return (
        min(float(jnp.min(wavelengths)) for wavelengths in wavelength_arrays),
        max(float(jnp.max(wavelengths)) for wavelengths in wavelength_arrays),
    )


def _region_loss_from_reflectance(reflectance: Array, target: Target) -> Array:
    requested = target.get_target_reflectance()[:, None]
    if target.goal == "match":
        violation = reflectance - requested
    else:
        violation = jnp.maximum(reflectance - requested, 0.0)
    squared = target.get_weights()[:, None] * jnp.square(violation)
    if target.aggregate == "mean":
        return jnp.mean(squared)
    count = squared.size
    smooth_max = (
        logsumexp(_SOFT_MAX_SHARPNESS * squared)
        - jnp.log(jnp.asarray(count, dtype=squared.dtype))
    ) / _SOFT_MAX_SHARPNESS
    return jnp.maximum(smooth_max, 0.0)


def compute_merit(
    params: Array,
    stack: Stack,
    target: Target | MultiTarget,
    param_layout: ParamLayout,
    fixed_nk_data: dict | None = None,
) -> Array:
    """Evaluate the weighted sum of all active target regions."""
    if fixed_nk_data is None:
        fixed_nk_data = _precompute_fixed_nk_data(stack)
    thicknesses, tunable_n = param_layout.unpack(params)
    loss = jnp.asarray(0.0)
    for region in _regions(target):
        if region.weight == 0.0:
            continue
        reflectance = compute_reflectance(
            stack,
            region.get_wavelength_array(),
            region.get_angle_array(),
            region.polarization,
            thicknesses,
            tunable_n,
            fixed_nk_data,
        )
        loss = loss + region.weight * _region_loss_from_reflectance(reflectance, region)
    return loss


def compute_robust_merit(
    params: Array,
    stack: Stack,
    target: Target | MultiTarget,
    param_layout: ParamLayout,
    perturbations: Array,
    fixed_nk_data: dict,
    beta: float,
    alpha: float,
) -> Array:
    """Evaluate the multi-target objective over manufacturing perturbations."""
    perturbed_params = jnp.clip(params[None, :] + perturbations, 0.0, 1.0)
    sample_losses = jax.vmap(
        lambda sample: compute_merit(sample, stack, target, param_layout, fixed_nk_data)
    )(perturbed_params)
    robust_loss = (1.0 - beta) * jnp.mean(sample_losses) + beta * jnp.max(sample_losses)
    if alpha > 0.0:
        gradient = jax.grad(compute_merit)(
            params, stack, target, param_layout, fixed_nk_data
        )
        robust_loss = robust_loss + alpha * jnp.sum(jnp.square(gradient))
    return robust_loss


def compute_rt_polarized(
    stack: Stack,
    wavelengths: Array,
    angles: Array,
    thickness_params: Array,
    tunable_n_params: Array,
    fixed_nk_data: dict | None = None,
) -> tuple[Array, Array]:
    """Return ``(R, T)`` with s/p polarization on the final axis."""
    if fixed_nk_data is None:
        fixed_nk_data = _precompute_fixed_nk_data(stack)
    reflectance_s, transmittance_s = compute_rt(
        stack,
        wavelengths,
        angles,
        "s",
        thickness_params,
        tunable_n_params,
        fixed_nk_data,
    )
    reflectance_p, transmittance_p = compute_rt(
        stack,
        wavelengths,
        angles,
        "p",
        thickness_params,
        tunable_n_params,
        fixed_nk_data,
    )
    return (
        jnp.stack((reflectance_s, reflectance_p), axis=-1),
        jnp.stack((transmittance_s, transmittance_p), axis=-1),
    )


def _validate_robust_options(num_samples: int, beta: float, alpha: float) -> None:
    """Validate manufacturing-robust objective controls before JAX tracing."""
    if num_samples < 1:
        raise ValueError("num_samples must be positive for robust optimization")
    if not math.isfinite(beta) or not 0.0 <= beta <= 1.0:
        raise ValueError("beta must be finite and between 0 and 1")
    if not math.isfinite(alpha) or alpha < 0.0:
        raise ValueError("alpha must be finite and non-negative")


def _optimized_layers(stack: Stack, thicknesses: Array, tunable_n: Array) -> list[Layer]:
    """Rebuild an Atlas layer list from normalized optimizer output."""
    result_films = []
    tunable_index = 0
    for film_index, layer in enumerate(stack.film_layers):
        result_layer = Layer(
            material=layer.material,
            thickness=float(thicknesses[film_index]),
            refractive_index=layer.refractive_index,
            vary_thickness=layer.vary_thickness,
            vary_n=layer.vary_n,
            thickness_bounds=layer.thickness_bounds,
            n_bounds=layer.n_bounds,
            thickness_tolerance=layer.thickness_tolerance,
            n_tolerance=layer.n_tolerance,
        )
        if layer.material.is_tunable:
            result_layer.refractive_index = float(tunable_n[tunable_index])
            tunable_index += 1
        result_films.append(result_layer)
    return [stack.layers[0], *result_films, stack.layers[-1]]


def _evaluate_region(
    stack: Stack,
    region: Target,
    thicknesses: Array,
    tunable_n: Array,
    fixed_nk_data: dict,
) -> RegionResult:
    """Evaluate one target region for the final optimization report."""
    reflectance = compute_reflectance(
        stack,
        region.get_wavelength_array(),
        region.get_angle_array(),
        region.polarization,
        thicknesses,
        tunable_n,
        fixed_nk_data,
    )
    requested = region.get_target_reflectance()[:, None]
    violation = (
        jnp.abs(reflectance - requested)
        if region.goal == "match"
        else jnp.maximum(reflectance - requested, 0.0)
    )
    return RegionResult(
        name=region.name,
        goal=region.goal,
        aggregate=region.aggregate,
        weight=region.weight,
        merit=float(_region_loss_from_reflectance(reflectance, region)),
        worst_violation=float(jnp.max(violation)),
        wavelengths_nm=region.get_wavelength_array() * 1e9,
        angles_deg=jnp.rad2deg(region.get_angle_array()),
        target_reflectance=region.get_target_reflectance(),
        reflectance=reflectance,
    )


class OpticalDesigner:
    """Atlas-compatible designer whose objective supports ``MultiTarget``."""

    def __init__(self, layers: list[Layer], target: Target | MultiTarget):
        self.stack = Stack(layers=layers)
        self.target = target
        self._warn_wavelength_coverage()

    def _warn_wavelength_coverage(self) -> None:
        target_min, target_max = _target_wavelength_bounds(self.target)
        for layer in self.stack.layers:
            coverage = layer.material.wavelength_range_m
            if coverage is None:
                continue
            coverage_min, coverage_max = coverage
            if target_min < coverage_min - 1e-15 or target_max > coverage_max + 1e-15:
                warnings.warn(
                    f"Target wavelengths [{target_min * 1e9:.1f}, "
                    f"{target_max * 1e9:.1f}] nm fall outside material "
                    f"{layer.material.name!r} coverage "
                    f"[{coverage_min * 1e9:.1f}, {coverage_max * 1e9:.1f}] nm; "
                    "its refractive index will be clamped at the edges.",
                    stacklevel=2,
                )

    def optimize(
        self,
        method: str = "lbfgs",
        max_iterations: int = 5000,
        tolerance: float = 1e-6,
        seed: int = 42,
        callback: Callable | None = None,
        robust: bool = False,
        num_samples: int = 32,
        beta: float = 0.0,
        alpha: float = 0.0,
        stepsize: float = 0.2,
        temperature: float = 0.01,
        local_maxiter: int = 500,
        local_tol: float = 1e-8,
    ) -> OptimizationResult:
        """Optimize the coating with the same options as Atlas's designer."""
        param_layout = ParamLayout.from_stack(self.stack)
        initial_params = param_layout.pack_initial(self.stack)
        if param_layout.total_params == 0:
            raise ValueError("No variable coating parameters to optimize")
        fixed_nk_data = _precompute_fixed_nk_data(self.stack)

        if robust:
            _validate_robust_options(num_samples, beta, alpha)
            perturbations = generate_perturbations(
                param_layout.total_params,
                num_samples,
                param_layout.get_tolerances_normalized(),
                seed=seed,
            )

            def objective(params):
                return compute_robust_merit(
                    params,
                    self.stack,
                    self.target,
                    param_layout,
                    perturbations,
                    fixed_nk_data,
                    beta,
                    alpha,
                )
        else:

            def objective(params):
                return compute_merit(
                    params, self.stack, self.target, param_layout, fixed_nk_data
                )

        if method == "lbfgs":
            optimizer = LBFGSOptimizer(
                maxiter=max_iterations, tol=tolerance, callback=callback
            )
        elif method == "basin_hopping":
            optimizer = BasinHoppingOptimizer(
                n_iterations=max_iterations,
                temperature=temperature,
                stepsize=stepsize,
                local_optimizer=LBFGSOptimizer(maxiter=local_maxiter, tol=local_tol),
                seed=seed,
                callback=callback,
            )
        else:
            raise ValueError(f"Unknown method {method!r}; use 'lbfgs' or 'basin_hopping'")

        optimizer_result = optimizer.optimize(
            objective, initial_params, param_layout.get_scipy_bounds()
        )
        return self._build_result(
            optimizer_result.params,
            param_layout,
            optimizer_result.merit,
            optimizer_result.history,
            optimizer_result.converged,
            fixed_nk_data,
        )

    def evaluate(
        self,
        layers: list[Layer] | None = None,
        wavelengths: Array | None = None,
        angles: Array | None = None,
        polarization: str | None = None,
    ) -> Array:
        """Evaluate a stack, defaulting to the primary target region."""
        stack = Stack(layers=layers) if layers is not None else self.stack
        primary = _primary(self.target)
        wavelength_m = (
            primary.get_wavelength_array()
            if wavelengths is None
            else jnp.asarray(wavelengths) * 1e-9
        )
        angle_rad = (
            primary.get_angle_array()
            if angles is None
            else jnp.deg2rad(jnp.asarray(angles))
        )
        return compute_reflectance(
            stack,
            wavelength_m,
            angle_rad,
            polarization or primary.polarization,
            stack.get_thickness_array(),
            stack.get_tunable_n_array(),
            _precompute_fixed_nk_data(stack),
        )

    def _build_result(
        self,
        params: Array,
        param_layout: ParamLayout,
        merit: float,
        history: list[float],
        converged: bool,
        fixed_nk_data: dict,
    ) -> OptimizationResult:
        thicknesses, tunable_n = param_layout.unpack(params)
        result_layers = _optimized_layers(self.stack, thicknesses, tunable_n)
        region_results = [
            _evaluate_region(
                self.stack, region, thicknesses, tunable_n, fixed_nk_data
            )
            for region in _regions(self.target)
        ]

        primary_result = region_results[0]
        result = OptimizationResult(
            layers=result_layers,
            merit=float(merit),
            reflectance=primary_result.reflectance,
            target_reflectance=primary_result.target_reflectance,
            wavelengths_nm=primary_result.wavelengths_nm,
            angles_deg=primary_result.angles_deg,
            history=history,
            converged=converged,
            nominal_merit=float(
                compute_merit(params, self.stack, self.target, param_layout, fixed_nk_data)
            ),
        )
        result.regions = region_results
        return result
