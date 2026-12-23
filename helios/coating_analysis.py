"""Replay saved Perseus geometry and propagate angle-dependent coating R and T.

Geometry is cached by (reflected mirror, upstream mirrors actually intersected).
This preserves finite-mirror misses while allowing manufacturing samples to reuse
ray paths. Coatings change intensity, not geometry. s/p are propagated separately.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from scipy.interpolate import RegularGridInterpolator

from apollo14.binning import make_sample_lattice
from apollo14.elements.aperture import RectangularAperture
from apollo14.elements.glass_block import GlassBlock, GlassFace
from apollo14.elements.partial_mirror import (
    PartialMirror,
    PreparedMirrorStackSeg,
    PreparedReflectMirrorSeg,
)
from apollo14.elements.pupil import RectangularPupil
from apollo14.geometry import snell_refract
from apollo14.materials import material_from_name, refractive_index
from apollo14.projector import FovGrid, Projector
from apollo14.route import Route
from apollo14.spectral import SpectralTable
from apollo14.system import OpticalSystem
from apollo14.trace import prepare_route, trace_rays
from apollo14.units import nm
from helios.merit import build_combiner_branch_routes
from helios.photometry import chromaticity_xy_np, luminance_weights_np


def restore_system(data):
    """Restore serialized surfaces verbatim; never use today's geometry defaults."""
    system = OpticalSystem(env_material=material_from_name(data["env_material"]))
    for saved in data["elements"]:
        values = dict(saved)
        kind = values.pop("type")
        if kind == "GlassBlock":
            faces = []
            for saved_face in values.pop("faces"):
                face = dict(saved_face)
                coating = face.pop("coating_reflectance")
                face["coating_reflectance"] = SpectralTable(
                    jnp.asarray(coating["wavelengths"]), jnp.asarray(coating["values"])
                )
                for key in ("position", "normal", "vertices"):
                    face[key] = jnp.asarray(face[key])
                faces.append(GlassFace(**face))
            values["material"] = material_from_name(values["material"])
            values["position"] = jnp.asarray(values["position"])
            element = GlassBlock(**values, faces=faces)
        else:
            classes = {
                "PartialMirror": PartialMirror,
                "RectangularAperture": RectangularAperture,
                "RectangularPupil": RectangularPupil,
            }
            if kind not in classes:
                raise ValueError(f"Unsupported saved element: {kind}")
            values.pop("curve", None)  # saved samples are authoritative
            for key in ("position", "normal", "wavelengths", "reflectance"):
                if key in values:
                    values[key] = jnp.asarray(values[key])
            element = classes[kind](**values)
        system.add(element)
    return system


@dataclass
class AnalysisContext:
    system: OpticalSystem
    projector: Projector
    fov: FovGrid
    wavelengths_nm: np.ndarray
    eyebox: dict
    window_cells: int
    source: dict
    input_flux: float
    luminance_weights: np.ndarray


def load_context(source_dir, *, wavelengths=None, rays=None, angles=None, window_cells=3):
    source_dir = Path(source_dir)
    source = json.loads((source_dir / "optimization_report.json").read_text())
    manifest = json.loads((source_dir / "manifest.json").read_text())
    if source["system"] != manifest["system"]:
        raise ValueError("Source manifest and optimization report describe different systems")
    system = restore_system(source["system"])
    projector_data = dict(manifest["projector"])
    spectrum = projector_data.pop("spectrum")
    if spectrum is None:
        raise ValueError("Saved projector must include its measured spectrum")
    projector_data["spectrum"] = (
        jnp.asarray(spectrum["wavelengths"]),
        jnp.asarray(spectrum["radiance"]),
    )
    for key in ("position", "direction"):
        projector_data[key] = jnp.asarray(projector_data[key])
    if rays:
        projector_data["nx"], projector_data["ny"] = rays
    projector = Projector(**projector_data)
    scan = manifest["scan"]
    num_x, num_y = angles or (scan["num_x"], scan["num_y"])
    fov = FovGrid(jnp.asarray(scan["base_direction"]), scan["x_fov"], scan["y_fov"], num_x, num_y)
    with np.load(source_dir / "response.npz") as saved:
        stored_wavelengths = np.asarray(saved["wavelengths_nm"])
    if wavelengths is None:
        grid = stored_wavelengths
    else:
        grid = np.linspace(stored_wavelengths[0], stored_wavelengths[-1], wavelengths)
    if len(grid) < 2 or not np.all(np.diff(grid) > 0):
        raise ValueError("Analysis needs at least two increasing wavelengths")
    if not np.allclose(np.diff(grid), np.diff(grid).mean(), rtol=0.002):
        raise ValueError("Photometric integration currently requires a uniform wavelength grid")
    if grid[0] * nm < float(projector.spectrum[0][0]) or grid[-1] * nm > float(
        projector.spectrum[0][-1]
    ):
        raise ValueError("Trace band extends beyond the saved projector spectrum")
    if window_cells < 1 or window_cells % 2 != 1:
        raise ValueError("window_cells must be a positive odd integer")
    weights = luminance_weights_np(grid)
    spectral_input = np.interp(grid * nm, *map(np.asarray, projector.spectrum))
    input_flux = float(projector.nx * projector.ny * (spectral_input @ weights))
    if input_flux <= 0:
        raise ValueError("Projector photometric input must be positive")
    return AnalysisContext(
        system, projector, fov, grid, source["eyebox"], window_cells, source, input_flux, weights
    )


def validate_design(design, context):
    records = design["mirrors"]
    count = design["system"]["num_mirrors"]
    if len(records) != count or sorted(m["index"] for m in records) != list(range(count)):
        raise ValueError("Coating design must contain exactly one record for every mirror")
    records = sorted(records, key=lambda item: item["index"])
    mirrors = [element for element in context.system.elements if isinstance(element, PartialMirror)]
    if len(mirrors) != count:
        raise ValueError("Saved system and coating mirror counts disagree")
    for record in records:
        mirror = context.system.resolve(f"mirror_{record['index']}")
        target = record["target_reflectance"]
        predicted = np.interp(
            np.asarray(mirror.wavelengths) / nm, target["wavelengths_nm"], target["values"]
        )
        if not np.allclose(predicted, mirror.reflectance, atol=2e-6, rtol=2e-5):
            raise ValueError(f"Coating target does not match saved mirror {record['index']}")
        if not np.allclose(mirror.normal, mirrors[0].normal, atol=2e-6):
            raise ValueError("Separate scalar s/p propagation requires parallel mirrors")
        result = record["result"]
        if result["incident_medium"] != result["substrate"]:
            raise ValueError("Coatings must have the same embedding medium on both sides")
        material_from_name(result["incident_medium"])
        achieved = result["achieved_reflectance"]
        for axis in ("wavelengths_nm", "angles_deg"):
            values = np.asarray(achieved[axis])
            if (
                values.size < 2
                or not np.all(np.isfinite(values))
                or not np.all(np.diff(values) > 0)
            ):
                raise ValueError(f"Invalid coating {axis}")
        shape = (len(achieved["wavelengths_nm"]), len(achieved["angles_deg"]))
        for field in ("achieved_reflectance", "achieved_transmittance"):
            for channel in ("s_values", "p_values"):
                values = np.asarray(result[field][channel])
                if (
                    values.shape != shape
                    or not np.all(np.isfinite(values))
                    or np.any((values < -1e-5) | (values > 1 + 1e-5))
                ):
                    raise ValueError(f"Invalid {field}/{channel} for mirror {record['index']}")
        for channel in ("s_values", "p_values"):
            if (
                np.max(
                    np.asarray(achieved[channel])
                    + np.asarray(result["achieved_transmittance"][channel])
                )
                > 1.00002
            ):
                raise ValueError("Coating R + T exceeds one")
    return records


def incidence_angles(context):
    """Actual internal AOI per mirror/FOV/wavelength, including glass dispersion."""
    entry = context.system.resolve(("chassis", "back"))
    material = entry._block_material
    wavelengths = jnp.asarray(context.wavelengths_nm) * nm

    def one(wavelength, direction, normal):
        index = refractive_index(material, wavelength)
        facing = jnp.where(jnp.dot(direction, entry.normal) < 0, entry.normal, -entry.normal)
        refracted, _ = snell_refract(
            direction, facing, refractive_index(context.system.env_material, wavelength), index
        )
        cosine = jnp.abs(jnp.dot(refracted, normal))
        return jnp.rad2deg(jnp.arccos(jnp.clip(cosine, 0, 1)))

    mirrors = [e for e in context.system.elements if isinstance(e, PartialMirror)]
    mirrors.sort(key=lambda e: int(e.name.split("_")[-1]))
    return np.stack(
        [
            np.asarray(
                jax.vmap(
                    lambda direction, mirror=mirror: jax.vmap(
                        lambda wavelength: one(wavelength, direction, mirror.normal)
                    )(wavelengths)
                )(context.fov.flat_directions)
            )
            for mirror in mirrors
        ]
    )


def window_mean(values, ny, nx, kernel):
    """Spatial mean matching the optimizer; overlapping windows are not flux sums."""
    shaped = values.reshape(ny, nx, *values.shape[1:])
    windows = np.lib.stride_tricks.sliding_window_view(shaped, (kernel, kernel), axis=(0, 1))
    return windows.mean(axis=(-1, -2)).reshape(
        (ny - kernel + 1) * (nx - kernel + 1), *values.shape[1:]
    )


def geometric_route(route, wavelength):
    prepared = prepare_route(route, wavelength)
    segments = []
    for segment in prepared.segments:
        if isinstance(segment, PreparedMirrorStackSeg):
            segment = segment._replace(reflectance=jnp.zeros_like(segment.reflectance))
        elif isinstance(segment, PreparedReflectMirrorSeg):
            segment = segment._replace(reflectance=jnp.asarray(1.0))
        segments.append(segment)
    return Route(tuple(segments))


def build_geometry_cache(context, count, progress=print):
    """Cache binned geometric throughput by actual upstream intersection bitmask.

    Last two spatial rows are raw physical eyebox flux and full detector flux.
    All earlier rows are moving-window means. Out-of-grid hits are discarded.
    """
    box = context.eyebox
    padding = context.window_cells // 2
    nx, ny = box["nx"] + 2 * padding, box["ny"] + 2 * padding
    half_x = box["half_x"] * (nx / box["nx"])
    half_y = box["half_y"] * (ny / box["ny"])
    pupil = context.system.resolve("pupil")
    lattice = make_sample_lattice(pupil.position, pupil.normal, half_x, half_y, nx, ny)
    cells = box["nx"] * box["ny"]
    num_angles = len(context.fov.flat_directions)
    cache = {}
    for mirror_index, route in enumerate(build_combiner_branch_routes(context.system, count)):
        progress(f"Caching geometry for mirror {mirror_index}/{count - 1} ...")

        def at_wavelength(wavelength, route=route, mirror_index=mirror_index):
            prepared = geometric_route(route, wavelength)

            def at_direction(direction):
                traced = trace_rays(
                    prepared,
                    context.projector.generate_rays(direction=direction, wavelength=wavelength),
                )
                delta = traced.final_pos - lattice.center
                coord_x, coord_y = delta @ lattice.local_x, delta @ lattice.local_y
                cell_x = jnp.floor((coord_x + half_x) / (2 * half_x / nx)).astype(jnp.int32)
                cell_y = jnp.floor((coord_y + half_y) / (2 * half_y / ny)).astype(jnp.int32)
                inside = (cell_x >= 0) & (cell_x < nx) & (cell_y >= 0) & (cell_y < ny)
                # Standard branch: aperture, entry face, upstream mirrors, reflection, exit, pupil.
                mask = jnp.sum(
                    traced.valids[:, 2 : 2 + mirror_index].astype(jnp.int32)
                    * (1 << jnp.arange(mirror_index)),
                    axis=-1,
                )
                flux = jnp.where(traced.valids[:, -1], traced.final_intensity, 0)
                return mask, jnp.where(inside, cell_y * nx + cell_x, -1), flux

            return jax.vmap(at_direction)(context.fov.flat_directions)

        kernel = jax.jit(jax.vmap(at_wavelength))
        for start in range(0, len(context.wavelengths_nm), 8):
            wavelengths = context.wavelengths_nm[start : start + 8]
            padded = np.pad(wavelengths, (0, 8 - len(wavelengths)), mode="edge")
            masks, indices, fluxes = map(np.asarray, kernel(jnp.asarray(padded) * nm))
            for offset in range(len(wavelengths)):
                masks_w, indices_w, flux_w = masks[offset], indices[offset], fluxes[offset]
                for mask in np.unique(masks_w[flux_w > 0]):
                    key = (mirror_index, int(mask))
                    if key not in cache:
                        cache[key] = np.zeros(
                            (cells + 2, num_angles, len(context.wavelengths_nm)), dtype=np.float32
                        )
                    selected = (masks_w == mask) & (flux_w > 0)
                    angle_index = np.broadcast_to(np.arange(num_angles)[:, None], indices_w.shape)
                    bounded = selected & (indices_w >= 0)
                    raw = np.bincount(
                        (angle_index[bounded] * nx * ny + indices_w[bounded]).ravel(),
                        weights=flux_w[bounded],
                        minlength=num_angles * nx * ny,
                    ).reshape(num_angles, ny, nx)
                    spatial = raw.reshape(num_angles, -1).T
                    cache[key][:cells, :, start + offset] = window_mean(
                        spatial, ny, nx, context.window_cells
                    )
                    cache[key][cells, :, start + offset] = raw[
                        :, padding : padding + box["ny"], padding : padding + box["nx"]
                    ].sum(axis=(1, 2))
                    cache[key][cells + 1, :, start + offset] = np.where(selected, flux_w, 0).sum(
                        axis=-1
                    )
        # Each branch has a different route shape; release its compiled executable.
        kernel.clear_cache()
    if not cache:
        raise ValueError("No rays reach the saved pupil")
    return cache


def interpolate_coating(wavelengths, angles, values, trace_wavelengths, actual_angles):
    """Strict interpolation: never silently clamp outside characterized support."""
    query_wavelengths = np.broadcast_to(trace_wavelengths, actual_angles.shape)
    query = np.stack([query_wavelengths, actual_angles], axis=-1)
    return RegularGridInterpolator((wavelengths, angles), values, bounds_error=True)(query)


def combine_paths(cache, reflectance, transmittance, s_fraction=1.0, *, per_mirror=True):
    """R/T shapes (mirror, FOV, wavelength, polarization); preserve missed mirrors."""
    if not 0 <= s_fraction <= 1:
        raise ValueError("s_fraction must lie in [0,1]")
    total = np.zeros_like(next(iter(cache.values())), dtype=np.float64)
    contributions = (
        np.zeros((len(reflectance), *total.shape), dtype=np.float32) if per_mirror else None
    )
    for (mirror, mask), geometry in cache.items():
        flux = reflectance[mirror].copy()
        for upstream in range(mirror):
            if mask & (1 << upstream):
                flux *= transmittance[upstream]
        weight = s_fraction * flux[..., 0] + (1 - s_fraction) * flux[..., 1]
        contribution = geometry * weight[None, ...]
        total += contribution
        if contributions is not None:
            contributions[mirror] += contribution
    return total, contributions


def response_metrics(response, context, *, reference=None, color_limit=0.01):
    cells = context.eyebox["nx"] * context.eyebox["ny"]
    brightness = (
        np.einsum("saw,w->sa", response[:cells], context.luminance_weights) / context.input_flux
    )
    xy = chromaticity_xy_np(response[:cells], context.wavelengths_nm)
    color = np.linalg.norm(xy - np.array([0.3127, 0.3290]), axis=-1)
    lit = brightness > 1e-12
    target = context.source["merit_config"]["target_relative"]
    metrics = {
        "mean_brightness": float(brightness.mean()),
        "minimum_cell_fov_brightness": float(brightness.min()),
        "minimum_fov_mean_brightness": float(brightness.mean(axis=0).min()),
        "minimum_cell_mean_brightness": float(brightness.mean(axis=1).min()),
        "cell_mean_cv": float(brightness.mean(axis=1).std() / max(brightness.mean(), 1e-30)),
        "cell_fov_target_coverage": float(np.mean(brightness >= target)),
        "all_fov_cell_coverage": float(np.mean(np.all(brightness >= target, axis=1))),
        "dark_cell_fov_fraction": float(np.mean(~lit)),
        # Distance from the D65 white point. The panel's own white is not D65,
        # so this mostly measures the panel; it is a baseline, not a coating test.
        "maximum_d65_delta_xy": float(color[lit].max()) if np.any(lit) else None,
        "raw_eyebox_efficiency": float(
            (response[cells] @ context.luminance_weights).mean() / context.input_flux
        ),
        "detector_efficiency": float(
            (response[cells + 1] @ context.luminance_weights).mean() / context.input_flux
        ),
    }
    if reference is not None:
        ref_xy = chromaticity_xy_np(reference[:cells], context.wavelengths_nm)
        ref_lit = np.sum(reference[:cells], axis=-1) > 1e-12
        both = lit & ref_lit
        shift = np.linalg.norm(xy - ref_xy, axis=-1)
        # Coating-induced color change: compare with the ideal (target-curve)
        # design's own color at every eyebox cell / FOV point, not with D65.
        # The worst of the 64×144 points is one statistic; mean and p95 show
        # whether it is a single outlier or the whole field.
        metrics["maximum_delta_xy_from_ideal"] = float(shift[both].max()) if np.any(both) else None
        metrics["p95_delta_xy_from_ideal"] = (float(np.percentile(shift[both], 95))
                                              if np.any(both) else None)
        metrics["mean_delta_xy_from_ideal"] = float(shift[both].mean()) if np.any(both) else None
        metrics["color_pass_fraction"] = float(np.mean(both & (shift <= color_limit)))
    worst = np.unravel_index(np.argmin(brightness), brightness.shape)
    metrics["worst_brightness_cell_index"] = int(worst[0])
    metrics["worst_brightness_fov_index"] = int(worst[1])
    box = context.eyebox
    metrics["worst_brightness_eye_x_mm"] = float(
        -box["half_x"] + (worst[0] % box["nx"] + 0.5) * 2 * box["half_x"] / box["nx"]
    )
    metrics["worst_brightness_eye_y_mm"] = float(
        -box["half_y"] + (worst[0] // box["nx"] + 0.5) * 2 * box["half_y"] / box["ny"]
    )
    field = np.degrees(np.asarray(context.fov.angles_grid).reshape(-1, 2)[worst[1]])
    metrics["worst_brightness_fov_x_deg"] = float(field[0])
    metrics["worst_brightness_fov_y_deg"] = float(field[1])
    return metrics, brightness, color
