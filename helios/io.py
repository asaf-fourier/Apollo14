"""Persist a run's inputs to disk for later replay.

A "run" is everything needed to re-execute a trace from scratch: the git
SHA of apollo14, the optical system, the projector, and the scan config.
Assumes the working tree is clean — runs are produced by automated jobs
from committed code.

Serialized as JSON with floats rounded to 6 significant figures for a
compact, human-readable, browser-parseable artifact.
"""

import json
import math
import subprocess
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import jax.numpy as jnp
import numpy as np

import apollo14
from apollo14.projector import FovGrid, Projector
from apollo14.system import OpticalSystem

FLOAT_SIGFIGS = 6


@dataclass
class ScanConfig:
    base_direction: jnp.ndarray  # (3,)
    x_fov: float                 # radians
    y_fov: float                 # radians
    num_x: int
    num_y: int


def _round_sig(x: float, sigfigs: int = FLOAT_SIGFIGS) -> float:
    if not math.isfinite(x) or x == 0.0:
        return float(x)
    digits = sigfigs - math.floor(math.log10(abs(x))) - 1
    return round(float(x), digits)


def _to_list(a) -> Any:
    arr = np.asarray(a).tolist()

    def walk(v):
        if isinstance(v, list):
            return [walk(x) for x in v]
        if isinstance(v, float):
            return _round_sig(v)
        return v

    return walk(arr)


def _git_sha() -> str:
    repo = Path(apollo14.__file__).resolve().parent.parent
    return subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=repo, text=True
    ).strip()


def _serialize_projector(p: Projector) -> dict:
    out = {
        "position": _to_list(p.position),
        "direction": _to_list(p.direction),
        "beam_width": _round_sig(float(p.beam_width)),
        "beam_height": _round_sig(float(p.beam_height)),
        "nx": int(p.nx),
        "ny": int(p.ny),
        "falloff_x": _round_sig(float(p.falloff_x)),
        "falloff_y": _round_sig(float(p.falloff_y)),
        "cell_centered": bool(getattr(p, "cell_centered", False)),
        "spectrum": None,
    }
    if p.spectrum is not None:
        wls, rad = p.spectrum
        out["spectrum"] = {
            "wavelengths": _to_list(wls),
            "radiance": _to_list(rad),
        }
    return out


def _serialize_curve(curve) -> dict:
    """Serialize a :class:`apollo14.spectral.SpectralCurve` to a dict.

    Each curve type writes its own field set under a discriminating
    ``type`` key, so a reader can dispatch without importing the curve
    classes.
    """
    cls = type(curve).__name__
    if cls == "SumOfGaussiansCurve":
        return {
            "type": cls,
            "amplitude": _to_list(curve.amplitude),
            "sigma": _to_list(curve.sigma),
            "centers": _to_list(curve.centers),
        }
    if cls == "ConstantCurve":
        # Wavelength-flat reflectance — a single scalar per mirror, no
        # width or center to record.
        return {
            "type": cls,
            "amplitude": _to_list(curve.amplitude),
        }
    raise ValueError(f"No serializer for curve type {cls!r}")


def _serialize_element(e) -> dict:
    cls = type(e).__name__
    base = {"type": cls, "name": getattr(e, "name", None)}

    if cls == "PartialMirror":
        base.update({
            "position": _to_list(e.position),
            "normal": _to_list(e.normal),
            "width": _round_sig(float(e.width)),
            "height": _round_sig(float(e.height)),
            "wavelengths": _to_list(e.wavelengths),
            "reflectance": _to_list(e.reflectance),
        })
        if e.curve is not None:
            base["curve"] = _serialize_curve(e.curve)
    elif cls == "RectangularAperture":
        base.update({
            "position": _to_list(e.position),
            "normal": _to_list(e.normal),
            "width": _round_sig(float(e.width)),
            "height": _round_sig(float(e.height)),
            "inner_width": _round_sig(float(e.inner_width)),
            "inner_height": _round_sig(float(e.inner_height)),
        })
    elif cls == "RectangularPupil":
        base.update({
            "position": _to_list(e.position),
            "normal": _to_list(e.normal),
            "width": _round_sig(float(e.width)),
            "height": _round_sig(float(e.height)),
        })
    elif cls == "GlassBlock":
        base.update({
            "position": _to_list(e.position),
            "material": getattr(e.material, "name", None),
            "faces": [
                {
                    "name": f.name,
                    "position": _to_list(f.position),
                    "normal": _to_list(f.normal),
                    "vertices": _to_list(f.vertices),
                    "coating_reflectance": {
                        "wavelengths": _to_list(
                            f.coating_reflectance.wavelengths),
                        "values": _to_list(f.coating_reflectance.values),
                    },
                }
                for f in e.faces
            ],
        })
    else:
        raise ValueError(f"No serializer for element type {cls!r}")
    return base


def _serialize_system(sys: OpticalSystem) -> dict:
    return {
        "env_material": getattr(sys.env_material, "name", None),
        "elements": [_serialize_element(e) for e in sys.elements],
    }


def _serialize_scan(scan: ScanConfig) -> dict:
    return {
        "base_direction": _to_list(scan.base_direction),
        "x_fov": _round_sig(float(scan.x_fov)),
        "y_fov": _round_sig(float(scan.y_fov)),
        "num_x": int(scan.num_x),
        "num_y": int(scan.num_y),
    }


def save_run(
    run_dir: Path | str,
    system: OpticalSystem,
    projector: Projector,
    scan: ScanConfig,
    *,
    response: jnp.ndarray | None = None,
    pupil_x_mm: jnp.ndarray | None = None,
    pupil_y_mm: jnp.ndarray | None = None,
    scan_angles: jnp.ndarray | None = None,
    wavelengths_nm: jnp.ndarray | None = None,
    extra: dict | None = None,
) -> Path:
    """Write a run's inputs (and optionally results) to ``run_dir``.

    Inputs go to ``manifest.json`` (git sha, config, system, projector).
    Results, if provided, go to ``response.npz`` for later re-rendering:

    - ``response``: ``(S, A, 3)`` intensity per pupil sample, FOV angle, color.
    - ``pupil_x_mm``, ``pupil_y_mm``: 1D axes for reshaping ``response`` to a
      2D pupil grid ``(ny, nx)``. ``S`` must equal ``len(y) * len(x)``.
    - ``scan_angles``: ``(n_fov_y, n_fov_x, 2)`` in radians. ``A`` must equal
      ``n_fov_y * n_fov_x``.
    - ``wavelengths_nm``: ``(3,)`` RGB trace wavelengths, in nanometers.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    manifest = {
        "git_sha": _git_sha(),
        "timestamp": datetime.now(UTC).isoformat(),
        "scan": _serialize_scan(scan),
        "projector": _serialize_projector(projector),
        "system": _serialize_system(system),
    }
    if extra is not None:
        manifest["extra"] = extra

    (run_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))

    if response is not None:
        if pupil_x_mm is None or pupil_y_mm is None or scan_angles is None:
            raise ValueError(
                "response requires pupil_x_mm, pupil_y_mm, and scan_angles")
        arrays = {
            "response": np.asarray(response),
            "pupil_x_mm": np.asarray(pupil_x_mm),
            "pupil_y_mm": np.asarray(pupil_y_mm),
            "scan_angles": np.asarray(scan_angles),
        }
        if wavelengths_nm is not None:
            arrays["wavelengths_nm"] = np.asarray(wavelengths_nm)
        np.savez(run_dir / "response.npz", **arrays)

    return run_dir


def _serialize_fov_grid(fov_grid: FovGrid) -> dict:
    return {
        "x_fov": _round_sig(float(fov_grid.angles_grid[:, :, 0].max()
                                  - fov_grid.angles_grid[:, :, 0].min())),
        "y_fov": _round_sig(float(fov_grid.angles_grid[:, :, 1].max()
                                  - fov_grid.angles_grid[:, :, 1].min())),
        "num_x": int(fov_grid.num_x),
        "num_y": int(fov_grid.num_y),
    }


def _serialize_combiner_params(params) -> dict:
    return {
        "spacings": _to_list(params.spacings),
        "curve": _serialize_curve(params.curves),
    }


def _serialize_merit_config(config) -> dict:
    return {
        "target_relative": _round_sig(float(config.target_relative)),
        "shape_floor_epsilon": float(config.shape_floor_epsilon),
        "weight_target": _round_sig(float(config.weight_target)),
        "weight_shape": _round_sig(float(config.weight_shape)),
    }


def _serialize_merit_breakdown(breakdown: dict) -> dict:
    return {k: _round_sig(float(v)) for k, v in breakdown.items()}


def save_optimization_report(
    run_dir: Path | str,
    *,
    system: OpticalSystem,
    projectors: list[Projector],
    fov_grid: FovGrid,
    merit_config,
    optimizer_config: dict,
    param_bounds,
    initial_params,
    final_params,
    initial_breakdown: dict,
    final_breakdown: dict,
    loss_history: list[float],
    eyebox_config: dict,
) -> Path:
    """Write an optimization report to ``run_dir/optimization_report.json``.

    Reuses existing serializers for the system and projectors.  Captures
    everything needed to reproduce or compare an optimization run.
    """
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    report = {
        "git_sha": _git_sha(),
        "timestamp": datetime.now(UTC).isoformat(),
        "system": _serialize_system(system),
        "projectors": [_serialize_projector(p) for p in projectors],
        "fov_grid": _serialize_fov_grid(fov_grid),
        "eyebox": {
            "half_x": _round_sig(float(eyebox_config["half_x"])),
            "half_y": _round_sig(float(eyebox_config["half_y"])),
            "nx": int(eyebox_config["nx"]),
            "ny": int(eyebox_config["ny"]),
        },
        "merit_config": _serialize_merit_config(merit_config),
        "optimizer": optimizer_config,
        "param_bounds": {
            "spacing_min_mm": _round_sig(float(param_bounds.spacing_min_mm)),
            "spacing_max_mm": _round_sig(float(param_bounds.spacing_max_mm)),
            "amplitude_min": _round_sig(float(param_bounds.amplitude_min)),
            "amplitude_max": _round_sig(float(param_bounds.amplitude_max)),
            "fwhm_min_nm": _round_sig(float(param_bounds.fwhm_min_nm)),
            "fwhm_max_nm": _round_sig(float(param_bounds.fwhm_max_nm)),
            "chassis_usable_mm": _round_sig(float(param_bounds.chassis_usable_mm)),
        },
        "initial_params": _serialize_combiner_params(initial_params),
        "final_params": _serialize_combiner_params(final_params),
        "initial_merit": _serialize_merit_breakdown(initial_breakdown),
        "final_merit": _serialize_merit_breakdown(final_breakdown),
        "loss_history": [_round_sig(v) for v in loss_history],
    }

    path = run_dir / "optimization_report.json"
    path.write_text(json.dumps(report, indent=2))
    return path


# ── Self-contained system snapshot (system.json) ────────────────────────────
#
# Unlike the run manifest / optimization report (compact, 6 significant
# figures, internal units), the snapshot is written for *reproduction*:
# explicit units, 9 significant figures (float32 round-trips exactly), every
# planar surface's in-plane axes, the glass n(λ) table, and the FOV / eyebox
# conventions. During replay, registered project CSVs take precedence over
# saved material samples; other materials are rebuilt from the snapshot.

SYSTEM_SNAPSHOT_FORMAT = "apollo14.system_snapshot/1"
SNAPSHOT_SIGFIGS = 9
SNAPSHOT_UNITS = {"length": "mm", "wavelength": "nm", "angle": "deg",
                  "projector_radiance": "W/sr/m^2/nm (as measured)"}
_MATERIAL_TABLE_RANGE_NM = (380.0, 800.0)


def _precise(value) -> Any:
    array = np.asarray(value, dtype=float).tolist()

    def walk(item):
        if isinstance(item, list):
            return [walk(element) for element in item]
        return _round_sig(item, SNAPSHOT_SIGFIGS)

    return walk(array)


def _git_status() -> dict:
    repo = Path(apollo14.__file__).resolve().parent.parent
    changed = subprocess.check_output(
        ["git", "status", "--porcelain"], cwd=repo, text=True).splitlines()
    return {"sha": _git_sha(), "dirty": bool(changed),
            "changed_files": [line[3:] for line in changed]}


def _axis_angles_deg(vector) -> list[float]:
    """Angles between a unit vector and world +x, +y, +z, in degrees."""
    unit_vector = np.asarray(vector, dtype=float)
    unit_vector = unit_vector / np.linalg.norm(unit_vector)
    return _precise(np.degrees(np.arccos(np.clip(unit_vector, -1.0, 1.0))))


def _material_table(material) -> dict:
    """n, k of ``material`` on its native grid (or 1 nm) within the visible."""
    native_wavelengths_m = getattr(material, "_wl_m", None)
    low_nm, high_nm = _MATERIAL_TABLE_RANGE_NM
    if native_wavelengths_m is not None:
        wavelengths_nm = np.asarray(native_wavelengths_m, dtype=float) * 1e9
        in_range = (wavelengths_nm >= low_nm - 1e-6) & (wavelengths_nm <= high_nm + 1e-6)
        wavelengths_nm = wavelengths_nm[in_range]
    else:
        wavelengths_nm = np.arange(low_nm, high_nm + 0.5, 1.0)
    nk = np.asarray(material.compute_nk(jnp.asarray(wavelengths_nm * 1e-9)))
    return {"wavelengths_nm": _precise(wavelengths_nm),
            "n": _precise(np.real(nk)), "k": _precise(np.imag(nk))}


def _planar_frame(normal) -> dict:
    from apollo14.geometry import compute_local_axes
    local_x, local_y = compute_local_axes(jnp.asarray(normal))
    return {"local_x": _precise(local_x), "local_y": _precise(local_y),
            "normal_angles_to_world_xyz_deg": _axis_angles_deg(normal)}


def _snapshot_element(element) -> dict:
    kind = type(element).__name__
    entry = {"type": kind, "name": element.name}
    if kind == "GlassBlock":
        entry.update({
            "position_mm": _precise(element.position),
            "material": element.material.name,
            "faces": [{
                "name": face.name,
                "position_mm": _precise(face.position),
                "normal": _precise(face.normal),
                **_planar_frame(face.normal),
                "vertices_mm": _precise(face.vertices),
                "coating_reflectance": {
                    "wavelengths_nm": _precise(np.asarray(face.coating_reflectance.wavelengths) / 1e-6),
                    "values": _precise(face.coating_reflectance.values),
                },
            } for face in element.faces],
        })
        return entry
    if kind not in ("PartialMirror", "RectangularAperture", "RectangularPupil"):
        raise ValueError(f"No snapshot serializer for element type {kind!r}")
    entry.update({
        "position_mm": _precise(element.position),
        "normal": _precise(element.normal),
        **_planar_frame(element.normal),
        "width_mm": _round_sig(float(element.width), SNAPSHOT_SIGFIGS),
        "height_mm": _round_sig(float(element.height), SNAPSHOT_SIGFIGS),
        "size_convention": "width along local_x, height along local_y",
    })
    if kind == "RectangularAperture":
        entry.update({
            "inner_width_mm": _round_sig(float(element.inner_width), SNAPSHOT_SIGFIGS),
            "inner_height_mm": _round_sig(float(element.inner_height), SNAPSHOT_SIGFIGS),
        })
    if kind == "PartialMirror":
        entry["reflectance"] = {
            "wavelengths_nm": _precise(np.asarray(element.wavelengths) / 1e-6),
            "values": _precise(element.reflectance),
        }
        if element.curve is not None:
            entry["curve"] = _serialize_curve(element.curve)
    return entry


def _snapshot_distances(system: OpticalSystem, projector: Projector) -> dict:
    """Cross-check distances: mirror pitch, projector / pupil clearances."""
    mirrors = [e for e in system.elements if type(e).__name__ == "PartialMirror"]
    blocks = [e for e in system.elements if type(e).__name__ == "GlassBlock"]
    apertures = [e for e in system.elements if type(e).__name__ == "RectangularAperture"]
    pupils = [e for e in system.elements if type(e).__name__ == "RectangularPupil"]
    projector_position = np.asarray(projector.position, dtype=float)
    beam_direction = np.asarray(projector.direction, dtype=float)
    beam_direction = beam_direction / np.linalg.norm(beam_direction)

    def plane_distance(point, plane_position, plane_normal) -> float:
        return float(abs(np.dot(np.asarray(point, dtype=float) - np.asarray(plane_position),
                                np.asarray(plane_normal))))

    mirror_centers = np.array([np.asarray(m.position, dtype=float) for m in mirrors])
    center_steps = np.diff(mirror_centers, axis=0)
    distances = {
        "mirror_center_spacings_mm": _precise(np.linalg.norm(center_steps, axis=1)),
        "mirror_plane_pitch_mm": _precise([
            abs(float(np.dot(step, np.asarray(mirrors[index].normal))))
            for index, step in enumerate(center_steps)]),
        "projector_to_aperture_plane_along_beam_mm": {
            aperture.name: _round_sig(float(
                np.dot(np.asarray(aperture.position) - projector_position, np.asarray(aperture.normal))
                / np.dot(beam_direction, np.asarray(aperture.normal))), SNAPSHOT_SIGFIGS)
            for aperture in apertures},
        "projector_to_face_planes_mm": {
            f"{block.name}.{face.name}": _round_sig(
                plane_distance(projector_position, face.position, face.normal), SNAPSHOT_SIGFIGS)
            for block in blocks for face in block.faces},
        "projector_to_mirror_centers_mm": {
            mirror.name: _round_sig(float(np.linalg.norm(
                np.asarray(mirror.position) - projector_position)), SNAPSHOT_SIGFIGS)
            for mirror in mirrors},
    }
    for pupil in pupils:
        distances[f"{pupil.name}_center_to_face_planes_mm"] = {
            f"{block.name}.{face.name}": _round_sig(
                plane_distance(pupil.position, face.position, face.normal), SNAPSHOT_SIGFIGS)
            for block in blocks for face in block.faces}
        distances[f"{pupil.name}_plane_to_mirror_centers_mm"] = {
            mirror.name: _round_sig(
                plane_distance(mirror.position, pupil.position, pupil.normal), SNAPSHOT_SIGFIGS)
            for mirror in mirrors}
    return distances


def save_system_snapshot(
    run_dir: Path | str,
    *,
    system: OpticalSystem,
    projector: Projector,
    fov_grid: FovGrid,
    eyebox: dict,
    design_parameters: dict | None = None,
    builder: str | None = None,
    filename: str = "system.json",
) -> Path:
    """Write a self-contained, reproducible description of the system.

    ``eyebox`` holds ``center`` and ``normal`` (the plane the merit grid lies
    on), ``half_x``/``half_y``, ``nx``/``ny`` and optionally
    ``eye_pupil_window_cells``. ``design_parameters`` is the builder's
    design-intent dict (e.g. :func:`apollo14.perseus.perseus_design_parameters`).
    """
    from apollo14.geometry import compute_local_axes
    from apollo14.projector import scan_axes

    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)

    materials = {system.env_material.name: _material_table(system.env_material)}
    for element in system.elements:
        material = getattr(element, "material", None)
        if material is not None:
            materials[material.name] = _material_table(material)

    beam_local_x, beam_local_y = projector.beam_basis()
    projector_entry = {
        "position_mm": _precise(projector.position),
        "direction": _precise(projector.direction),
        "direction_angles_to_world_xyz_deg": _axis_angles_deg(projector.direction),
        "local_x": _precise(beam_local_x),
        "local_y": _precise(beam_local_y),
        "beam_width_mm": _round_sig(float(projector.beam_width), SNAPSHOT_SIGFIGS),
        "beam_height_mm": _round_sig(float(projector.beam_height), SNAPSHOT_SIGFIGS),
        "size_convention": "beam_width along local_x, beam_height along local_y",
        "nx": int(projector.nx),
        "ny": int(projector.ny),
        "cell_centered": bool(projector.cell_centered),
        "falloff_x_per_rad": float(projector.falloff_x),
        "falloff_y_per_rad": float(projector.falloff_y),
        "spectrum": None,
    }
    if projector.spectrum is not None:
        spectrum_wavelengths, spectrum_radiance = projector.spectrum
        projector_entry["spectrum"] = {
            "wavelengths_nm": _precise(np.asarray(spectrum_wavelengths) / 1e-6),
            "radiance": _precise(spectrum_radiance),
        }

    scan_angles = np.asarray(fov_grid.angles_grid, dtype=float)
    scan_axis_x, scan_axis_y = scan_axes(fov_grid.base_direction)
    fov_entry = {
        "base_direction": _precise(fov_grid.base_direction),
        "axis_x": _precise(scan_axis_x),
        "axis_y": _precise(scan_axis_y),
        "x_fov_deg": _round_sig(float(np.degrees(np.ptp(scan_angles[:, :, 0]))), SNAPSHOT_SIGFIGS),
        "y_fov_deg": _round_sig(float(np.degrees(np.ptp(scan_angles[:, :, 1]))), SNAPSHOT_SIGFIGS),
        "num_x": int(fov_grid.num_x),
        "num_y": int(fov_grid.num_y),
        "convention": ("angles = linspace(-fov/2, +fov/2, num) endpoint-inclusive; "
                       "direction = rotate(rotate(base, axis_y, angle_y), axis_x, angle_x), "
                       "right-handed"),
        "directions": _precise(np.asarray(fov_grid.flat_directions)),
        "angles_deg": _precise(np.degrees(scan_angles.reshape(-1, 2))),
    }

    eyebox_center = jnp.asarray(eyebox["center"])
    eyebox_normal = jnp.asarray(eyebox["normal"])
    eyebox_local_x, eyebox_local_y = compute_local_axes(eyebox_normal)
    eyebox_entry = {
        "center_mm": _precise(eyebox_center),
        "normal": _precise(eyebox_normal),
        "local_x": _precise(eyebox_local_x),
        "local_y": _precise(eyebox_local_y),
        "size_mm": _precise([2 * float(eyebox["half_x"]), 2 * float(eyebox["half_y"])]),
        "grid": [int(eyebox["nx"]), int(eyebox["ny"])],
        "cell_pitch_mm": _precise([2 * float(eyebox["half_x"]) / int(eyebox["nx"]),
                                   2 * float(eyebox["half_y"]) / int(eyebox["ny"])]),
        "convention": "cell-centred grid; x along local_x, y along local_y",
    }
    if "eye_pupil_window_cells" in eyebox:
        eyebox_entry["eye_pupil_window_cells"] = int(eyebox["eye_pupil_window_cells"])

    snapshot = {
        "format": SYSTEM_SNAPSHOT_FORMAT,
        "units": SNAPSHOT_UNITS,
        "provenance": {"git": _git_status(), "timestamp": datetime.now(UTC).isoformat(),
                       "builder": builder},
        "coordinate_frame": "world: +y up (toward projector), +z toward the eye",
        "design_parameters": design_parameters,
        "environment_material": system.env_material.name,
        "materials": materials,
        "elements": [_snapshot_element(element) for element in system.elements],
        "projector": projector_entry,
        "fov": fov_entry,
        "eyebox": eyebox_entry,
        "distances": _snapshot_distances(system, projector),
    }
    path = run_dir / filename
    path.write_text(json.dumps(snapshot, indent=2) + "\n")
    return path


def load_system_snapshot(path: Path | str) -> dict:
    """Rebuild the system described by a ``system.json`` snapshot.

    Registered project materials (including N-BASF2 aliases) use their current
    CSV data, consistently with optimization and export. Other materials use
    the stored n, k tables without consulting the Atlas catalog.
    Returns a dict with ``system`` (:class:`OpticalSystem`),
    ``projector`` (:class:`Projector`), ``fov_grid`` (:class:`FovGrid`) and the
    raw ``snapshot``.
    """
    from apollo14.elements.aperture import RectangularAperture
    from apollo14.elements.glass_block import GlassBlock, GlassFace
    from apollo14.elements.partial_mirror import PartialMirror
    from apollo14.elements.pupil import RectangularPupil
    from apollo14.materials import material_from_name
    from apollo14.spectral import SpectralTable
    from apollo14.units import deg, mm, nm

    snapshot = json.loads(Path(path).read_text())
    if snapshot.get("format") != SYSTEM_SNAPSHOT_FORMAT:
        raise ValueError(f"Not a {SYSTEM_SNAPSHOT_FORMAT} file: {path}")

    materials = {
        name: material_from_name(name, saved_table=table)
        for name, table in snapshot["materials"].items()}

    def vector(values, scale=1.0):
        return jnp.asarray(values, dtype=jnp.float32) * scale

    system = OpticalSystem(env_material=materials[snapshot["environment_material"]])
    for entry in snapshot["elements"]:
        kind = entry["type"]
        if kind == "GlassBlock":
            faces = [GlassFace(
                name=face["name"], position=vector(face["position_mm"], mm),
                normal=vector(face["normal"]), vertices=vector(face["vertices_mm"], mm),
                coating_reflectance=SpectralTable(
                    wavelengths=vector(face["coating_reflectance"]["wavelengths_nm"], nm),
                    values=vector(face["coating_reflectance"]["values"])),
            ) for face in entry["faces"]]
            system.add(GlassBlock(name=entry["name"], position=vector(entry["position_mm"], mm),
                                  material=materials[entry["material"]], faces=faces))
            continue
        planar = {"name": entry["name"], "position": vector(entry["position_mm"], mm),
                  "normal": vector(entry["normal"]),
                  "width": entry["width_mm"] * mm, "height": entry["height_mm"] * mm}
        if kind == "PartialMirror":
            system.add(PartialMirror(
                **planar, reflectance=vector(entry["reflectance"]["values"]),
                wavelengths=vector(entry["reflectance"]["wavelengths_nm"], nm)))
        elif kind == "RectangularAperture":
            system.add(RectangularAperture(
                **planar, inner_width=entry["inner_width_mm"] * mm,
                inner_height=entry["inner_height_mm"] * mm))
        elif kind == "RectangularPupil":
            system.add(RectangularPupil(**planar))
        else:
            raise ValueError(f"Unknown element type {kind!r} in {path}")

    projector_entry = snapshot["projector"]
    spectrum = None
    if projector_entry["spectrum"] is not None:
        spectrum = (vector(projector_entry["spectrum"]["wavelengths_nm"], nm),
                    vector(projector_entry["spectrum"]["radiance"]))
    projector = Projector(
        position=vector(projector_entry["position_mm"], mm),
        direction=vector(projector_entry["direction"]),
        beam_width=projector_entry["beam_width_mm"] * mm,
        beam_height=projector_entry["beam_height_mm"] * mm,
        nx=projector_entry["nx"], ny=projector_entry["ny"],
        falloff_x=projector_entry["falloff_x_per_rad"],
        falloff_y=projector_entry["falloff_y_per_rad"],
        spectrum=spectrum, cell_centered=projector_entry["cell_centered"])

    fov_entry = snapshot["fov"]
    fov_grid = FovGrid(vector(fov_entry["base_direction"]),
                       fov_entry["x_fov_deg"] * deg, fov_entry["y_fov_deg"] * deg,
                       num_x=fov_entry["num_x"], num_y=fov_entry["num_y"])
    return {"system": system, "projector": projector, "fov_grid": fov_grid,
            "snapshot": snapshot}
