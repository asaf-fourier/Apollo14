"""Turn an :class:`~apollo14.system.OpticalSystem` into a Zemax NSC prescription.

The prescription is a plain JSON document describing every non-sequential
object: its type, where it sits, how it is tilted, what it is made of and which
coating it carries. It is the exporter's testable artifact — all the geometry
that could silently be wrong lives here, is computed on this side, and is
checked by ``tests/test_export_perseus_zemax.py``. The generated ZOS-API script is then
a thin, dumb reader of this document.

A framed :class:`~apollo14.elements.aperture.RectangularAperture` occupies
three NSC rows: hidden outer and inner ``Rectangular Volume`` parents followed
by an absorbing ``Boolean Native`` result with the control string ``A-B``.

Object order in the document is the order objects are inserted into the
non-sequential component editor, and ``inside_of`` references are 1-based
indices into that order — matching the editor's own numbering. Boolean Native
parent references use those same 1-based indices.
"""

from dataclasses import dataclass, field
from typing import Any, NamedTuple

import numpy as np

from apollo14.elements.aperture import RectangularAperture
from apollo14.elements.glass_block import GlassBlock
from apollo14.elements.partial_mirror import PartialMirror
from apollo14.elements.pupil import RectangularPupil
from apollo14.export.zemax.formats.pob import (
    format_polygon_object,
    polygon_from_glass_block,
)
from apollo14.export.zemax.placement import (
    half_extents_in_zemax_frame,
    planar_placement,
    rectangle_frame_to_tilts,
    tilts_to_rotation,
    zemax_plane_axes,
)
from apollo14.units import nm

# Ray-splitting defaults. A cascade of M partial mirrors branches into 2^M
# paths, so OpticStudio's stock limits (which assume a handful of splits) cull
# exactly the light this model exists to measure.
DEFAULT_MAX_SEGMENTS = 400000
DEFAULT_MAX_INTERSECTIONS = 40000
DEFAULT_MAX_NESTED_TOUCHING_OBJECTS = 100
DEFAULT_MIN_RELATIVE_INTENSITY = 1e-5
DEFAULT_MIN_ABSOLUTE_INTENSITY = 1e-5
# Fallback for general callers; the Perseus example supplies its shared scan shape.
DEFAULT_DETECTOR_PIXELS = (140, 180)
PARTIAL_MIRROR_THICKNESS_MM = 0.001
# Boolean Native operates on solid parents. One micrometre is effectively a
# plane for this model while still giving the aperture a well-defined volume.
APERTURE_BOOLEAN_THICKNESS_MM = 0.001
# Source rotations are sent directly to OpticStudio. Nine decimal places are
# far below any meaningful angular tolerance while removing residues such as
# 6.000000000000001 from a grid that was defined as exactly 6 degrees.
SOURCE_TILT_DECIMALS = 9


class SourceSpec(NamedTuple):
    """One collimated projector beam — Apollo14 traces one per FOV direction.

    ``beam_local_x``/``beam_local_y`` are the axes ``beam_width`` and
    ``beam_height`` are measured along, i.e. what
    ``Projector._compute_basis(direction)`` returns for this direction. They are
    required rather than re-derived: the beam is 10 × 2 mm, so its roll about
    the pointing direction decides how much of it clears the 11 × 2 mm stop, and
    a roll convention invented here instead of taken from the projector would
    quietly change the answer.

    ``fov_x_deg``/``fov_y_deg`` are analysis metadata for the independently
    traced source direction. They do not alter its already-computed vector.
    ``power`` is the source's initial model state, while ``sweep_power`` is the
    source power used by the generated polychromatic field analysis runner. A
    zero initial power is represented in OpticStudio by zero analysis rays,
    because some ZOS-API releases retain a positive source power when zero is
    requested.
    """

    label: str
    position: np.ndarray  # (3,) world mm
    direction: np.ndarray  # (3,) unit
    beam_width: float  # mm, across beam_local_x
    beam_height: float  # mm, across beam_local_y
    beam_local_x: np.ndarray  # (3,) unit
    beam_local_y: np.ndarray  # (3,) unit
    power: float = 1.0
    layout_rays: int = 8
    analysis_rays: int = 200_000
    fov_x_deg: float | None = None
    fov_y_deg: float | None = None
    sweep_power: float = 1.0


@dataclass
class Prescription:
    """A complete Zemax model: the JSON document plus the files it references."""

    document: dict[str, Any]
    polygon_files: dict[str, str] = field(default_factory=dict)

    @property
    def objects(self) -> list[dict]:
        return self.document["objects"]

    def object_named(self, name: str) -> dict:
        """Return an object by its NSC comment or exported human-facing label."""
        for entry in self.objects:
            if name in (entry["comment"], entry.get("label")):
                return entry
        available = [
            entry["comment"]
            if entry.get("label") is None
            else f"{entry['label']} ({entry['comment']})"
            for entry in self.objects
        ]
        raise KeyError(f"No exported object {name!r}. Available: {available}")


def build_prescription(
    system,
    *,
    chassis_pivot,
    chassis_tilt_deg: float,
    sources: list[SourceSpec],
    trace_wavelengths,
    glass_names: dict[str, str],
    coating_names: dict[str, str] | None = None,
    face_coatings: dict[tuple[str, str], str] | None = None,
    detector_pixels: tuple[int, int] = DEFAULT_DETECTOR_PIXELS,
    coating_file: str | None = None,
    glass_catalog: str | None = None,
    max_segments: int = DEFAULT_MAX_SEGMENTS,
    max_intersections: int = DEFAULT_MAX_INTERSECTIONS,
    max_nested_touching_objects: int = DEFAULT_MAX_NESTED_TOUCHING_OBJECTS,
    min_relative_intensity: float = DEFAULT_MIN_RELATIVE_INTENSITY,
    min_absolute_intensity: float = DEFAULT_MIN_ABSOLUTE_INTENSITY,
) -> Prescription:
    """Build the prescription for ``system``.

    Args:
        system: the Apollo14 optical system to export.
        chassis_pivot: world point the chassis rotation was applied about
            (the combiner centre for Perseus).
        chassis_tilt_deg: that rotation, in degrees about world x, right-handed
            — for Perseus, minus the pantoscopic tilt. It is undone to recover
            object-local chassis vertices and then re-applied by the NSC row.
        sources: one entry per beam to emit; Apollo14 traces FOV directions one
            at a time, so all but the first are initially disabled. A zero
            ``SourceSpec.power`` is encoded as zero analysis rays in Zemax.
        trace_wavelengths: wavelengths to register in the system, in Apollo14's
            internal units.
        glass_names: Apollo14 material name → Zemax catalog glass name.
        coating_names: element name → coating name, for the partial mirrors.
        face_coatings: ``(object name, face name)`` → coating name. For
            partial mirrors, face names may be the mirror-side aliases
            ``front`` and ``back``. For polygon objects, use their actual face
            names from the exported geometry.
        detector_pixels: ``(x, y)`` pixel counts for the pupil detector.

    Returns:
        A :class:`Prescription`. Polygon object files it references are in
        ``polygon_files``, keyed by file name.
    """
    coating_names = coating_names or {}
    face_coatings = face_coatings or {}
    chassis_material_name = _resolve_chassis_material_name(system, glass_names)

    objects: list[dict] = []
    polygon_files: dict[str, str] = {}
    block_indices: dict[str, int] = {}

    for element in system.elements:
        if isinstance(element, GlassBlock):
            entry, polygon_text, file_name = _export_glass_block(
                element, chassis_pivot, chassis_tilt_deg, glass_names, face_coatings
            )
            polygon_files[file_name] = polygon_text
            block_indices[element.name] = len(objects) + 1
            entries = [entry]
        elif isinstance(element, RectangularAperture):
            entries = _export_aperture(element, first_index=len(objects) + 1)
        elif isinstance(element, PartialMirror):
            entries = [
                _export_partial_mirror(element, coating_names, face_coatings, chassis_material_name)
            ]
        elif isinstance(element, RectangularPupil):
            entries = [_export_pupil(element, detector_pixels)]
        else:
            raise TypeError(
                f"No Zemax export for element type {type(element).__name__!r} "
                f"({getattr(element, 'name', '?')})."
            )

        for entry in entries:
            entry["index"] = len(objects) + 1
            objects.append(entry)

    _assign_mirrors_inside_chassis(system, objects, block_indices)

    for source in sources:
        entry = _export_source(source)
        entry["index"] = len(objects) + 1
        objects.append(entry)

    wavelengths_um = [
        float(wavelength) / (1000.0 * nm)
        for wavelength in np.atleast_1d(np.asarray(trace_wavelengths))
    ]
    wavelength_weights = [1.0] * len(wavelengths_um)

    document = {
        "units": {"lens": "mm", "wavelength": "um"},
        "system": {
            "mode": "non_sequential",
            "wavelengths_um": wavelengths_um,
            "wavelength_weights": wavelength_weights,
            "ray_splitting": True,
            "max_segments": int(max_segments),
            "max_intersections": int(max_intersections),
            "max_nested_touching_objects": int(max_nested_touching_objects),
            "min_relative_intensity": float(min_relative_intensity),
            "min_absolute_intensity": float(min_absolute_intensity),
            "glass_catalog": glass_catalog,
            "coating_file": coating_file,
        },
        "objects": objects,
    }
    return Prescription(document=document, polygon_files=polygon_files)


def _resolve_chassis_material_name(system, glass_names):
    """Return the Zemax glass name for the chassis material, if any."""
    for element in system.elements:
        if not isinstance(element, GlassBlock):
            continue
        material_name = glass_names.get(element.material.name)
        if material_name is None:
            raise KeyError(
                f"No Zemax glass name given for chassis material "
                f"{element.material.name!r}; pass one via glass_names."
            )
        return material_name
    return None


def _export_glass_block(block, pivot, tilt_deg, glass_names, face_coatings):
    polygon, placement = polygon_from_glass_block(block, pivot, tilt_deg)
    file_name = f"{block.name}.POB"
    polygon_text = format_polygon_object(polygon, f"Apollo14 {block.name} — {block.material.name}")

    material_name = glass_names.get(block.material.name)
    if material_name is None:
        raise KeyError(
            f"No Zemax glass name given for material "
            f"{block.material.name!r}; pass one via glass_names."
        )

    # Face numbers in the polygon file follow the block's face order.
    coatings_by_face_number = {}
    for face_number, face in enumerate(block.faces, start=1):
        coating = face_coatings.get((block.name, face.name))
        if coating is not None:
            coatings_by_face_number[str(face_number)] = coating

    entry = {
        "type": "polygon",
        "comment": block.name,
        "position": [float(v) for v in placement.position],
        "tilt_deg": [float(v) for v in placement.tilt_deg],
        "material": material_name,
        "inside_of": 0,
        "data": {"polygon_file": file_name},
        "face_coatings": coatings_by_face_number,
    }
    return entry, polygon_text, file_name


def _export_aperture(aperture, *, first_index: int) -> list[dict]:
    """Export a framed aperture as an absorbing Boolean Native subtraction.

    ``RectangularAperture`` is a planar outer rectangle with a clear inner
    rectangle. OpticStudio's Boolean Native object needs volumetric parents, so
    the first two NSC rows are thin rectangular volumes and the third row is
    ``A-B``. The Boolean object's local axes come from parent A; its own row
    carries the optimized world placement. Keeping both parents at the global
    origin with identity tilts makes their local frames coincide and keeps them
    out of the optical layout once they are hidden.
    """
    outer_half_x, outer_half_y = half_extents_in_zemax_frame(
        aperture, f"{aperture.name} outer frame"
    )

    # ``half_extents_in_zemax_frame`` reads .width/.height. Give it the same
    # local-frame information with the opening's dimensions so its axis mapping
    # stays identical to the outer frame's mapping.
    class _InnerOpening:
        normal = aperture.normal
        width = aperture.inner_width
        height = aperture.inner_height
        _local_x = aperture._local_x

    inner_half_x, inner_half_y = half_extents_in_zemax_frame(
        _InnerOpening(), f"{aperture.name} opening"
    )
    if inner_half_x > outer_half_x or inner_half_y > outer_half_y:
        raise ValueError(
            f"Aperture opening ({2 * inner_half_x:.3f} × "
            f"{2 * inner_half_y:.3f} mm) is not inside its frame "
            f"({2 * outer_half_x:.3f} × {2 * outer_half_y:.3f} mm)."
        )

    parent_common = {
        "type": "rectangular_volume",
        "position": [0.0, 0.0, 0.0],
        "tilt_deg": [0.0, 0.0, 0.0],
        "material": "",
        "inside_of": 0,
        # A Boolean Native references its parents but they must not also trace
        # as standalone volumes or appear in the 3D layout.
        "ignore_rays": True,
        "do_not_draw": True,
    }
    outer_entry = {
        **parent_common,
        "comment": f"{aperture.name} outer (A)",
        "face_coatings": {},
        "data": {
            "x1_half_width": outer_half_x,
            "y1_half_width": outer_half_y,
            "z_length": APERTURE_BOOLEAN_THICKNESS_MM,
            "x2_half_width": outer_half_x,
            "y2_half_width": outer_half_y,
        },
    }
    inner_entry = {
        **parent_common,
        "comment": f"{aperture.name} inner (B)",
        "face_coatings": {},
        "data": {
            "x1_half_width": inner_half_x,
            "y1_half_width": inner_half_y,
            "z_length": APERTURE_BOOLEAN_THICKNESS_MM,
            "x2_half_width": inner_half_x,
            "y2_half_width": inner_half_y,
        },
    }

    placement = planar_placement(aperture, aperture.name)
    boolean_entry = {
        "type": "boolean_native",
        # The NSC Boolean Native parses its Comment field as the control
        # string, so this cannot be replaced by a human-readable object name.
        "comment": "A-B",
        "label": aperture.name,
        "position": [float(v) for v in placement.position],
        "tilt_deg": [float(v) for v in placement.tilt_deg],
        "material": "ABSORB",
        "inside_of": 0,
        "data": {
            "object_a": first_index,
            "object_b": first_index + 1,
        },
        "face_coatings": {},
        **_frame_record(aperture),
    }
    return [outer_entry, inner_entry, boolean_entry]


def _export_partial_mirror(mirror, coating_names, face_coatings, chassis_material_name):
    half_x, half_y = half_extents_in_zemax_frame(mirror, mirror.name)
    placement = planar_placement(mirror, mirror.name)

    entry = {
        "type": "rectangular_volume",
        "comment": mirror.name,
        "position": [float(v) for v in placement.position],
        "tilt_deg": [float(v) for v in placement.tilt_deg],
        "material": chassis_material_name or "",
        "inside_of": 0,
        "data": {
            "x1_half_width": half_x,
            "y1_half_width": half_y,
            "z_length": PARTIAL_MIRROR_THICKNESS_MM,
            "x2_half_width": half_x,
            "y2_half_width": half_y,
        },
        # NSC coatings live on faces; the mirror's front face is 1 and the
        # back face is 2. The helper below lets the caller configure faces by
        # side name instead of hard-coding row numbers everywhere.
        "face_coatings": _partial_mirror_face_coatings(mirror.name, coating_names, face_coatings),
        "reference_reflectance": {
            "wavelengths_nm": [float(w) / nm for w in mirror.wavelengths],
            "values": [float(r) for r in mirror.reflectance],
        },
    }
    return entry


def _partial_mirror_face_coatings(mirror_name, coating_names, face_coatings):
    """Return the face coating map for one partial mirror.

    ``coating_names`` remains a backward-compatible shorthand for the front
    face. ``face_coatings`` can override either face explicitly using
    ``front``/``back`` or the corresponding face numbers.
    """
    face_coatings = face_coatings or {}

    front_coating = _lookup_face_coating(face_coatings, mirror_name, ("front", "1", 1))
    if front_coating is None and mirror_name in coating_names:
        front_coating = coating_names[mirror_name]

    back_coating = _lookup_face_coating(face_coatings, mirror_name, ("back", "2", 2))

    coatings_by_face_number = {}
    if front_coating is not None:
        coatings_by_face_number["1"] = front_coating
    if back_coating is not None:
        coatings_by_face_number["2"] = back_coating
    return coatings_by_face_number


def _lookup_face_coating(face_coatings, object_name, face_aliases):
    """Resolve one face coating from the user-facing face aliases."""
    for face_alias in face_aliases:
        coating = face_coatings.get((object_name, str(face_alias)))
        if coating is not None:
            return coating
    return None


def _export_pupil(pupil, detector_pixels):
    placement = planar_placement(pupil, pupil.name)
    half_x, half_y = half_extents_in_zemax_frame(pupil, pupil.name)
    pixels_x, pixels_y = detector_pixels

    entry = {
        "type": "detector_rectangle",
        "comment": pupil.name,
        "position": [float(v) for v in placement.position],
        "tilt_deg": [float(v) for v in placement.tilt_deg],
        "material": "",
        "inside_of": 0,
        "data": {
            "half_width_x": half_x,
            "half_width_y": half_y,
            "pixels_x": int(pixels_x),
            "pixels_y": int(pixels_y),
        },
        **_frame_record(pupil),
    }
    return entry


def _frame_record(element) -> dict:
    """Record both frames a planar element has, so readers can align them.

    The exported frame is chosen for an unambiguous single tilt, which for the
    pupil (normal ``[0, 0, -1]``) comes out rotated 180° from the frame
    ``compute_local_axes`` gives Apollo14 — both in-plane axes flip. A detector
    CSV compared against an Apollo14 pupil map without accounting for that would
    be silently upside down and backwards, so both frames travel with the
    object.
    """
    export_x, export_y = zemax_plane_axes(element.normal, element.name)
    return {
        "zemax_local_axes_world": {
            "x": [float(v) for v in export_x],
            "y": [float(v) for v in export_y],
        },
        "apollo14_local_axes_world": {
            "x": [float(v) for v in np.asarray(element._local_x, dtype=float)],
            "y": [float(v) for v in np.asarray(element._local_y, dtype=float)],
        },
    }


def _export_source(source: SourceSpec):
    direction = np.asarray(source.direction, dtype=float)
    if direction.shape != (3,) or not np.all(np.isfinite(direction)):
        raise ValueError(f"Source {source.label!r} direction must be a finite 3-vector.")
    direction_norm = float(np.linalg.norm(direction))
    if direction_norm == 0.0:
        raise ValueError(f"Source {source.label!r} direction must be non-zero.")
    direction = direction / direction_norm

    # Match the projector's whole frame, not just where it points — see
    # SourceSpec on why the beam's roll matters here.
    raw_tilts = rectangle_frame_to_tilts(
        source.beam_local_x, source.beam_local_y, direction, source.label
    )
    tilts = tuple(_rounded_source_tilt(value) for value in raw_tilts)
    traced_direction = tilts_to_rotation(*tilts)[:, 2]
    direction_error = float(np.linalg.norm(traced_direction - direction))
    if direction_error > 1e-9:
        raise ValueError(
            f"Source {source.label!r} changed direction by {direction_error:.3e} "
            "when its Zemax tilts were rounded."
        )

    fov_angles_deg = _source_fov_angles_deg(source)
    initial_power = _finite_nonnegative_source_value(source.power, source.label, "power")
    sweep_power = _finite_nonnegative_source_value(source.sweep_power, source.label, "sweep_power")

    entry = {
        "type": "source_two_angle",
        "comment": (
            f"{source.label} dir=({direction[0]:.6f},{direction[1]:.6f},{direction[2]:.6f})"
        ),
        "label": source.label,
        "position": [float(v) for v in np.asarray(source.position, dtype=float)],
        "tilt_deg": list(tilts),
        "material": "",
        "inside_of": 0,
        "data": {
            "half_width_x": float(source.beam_width) / 2.0,
            "half_width_y": float(source.beam_height) / 2.0,
            # Zero half angles make the beam collimated, matching Apollo14's
            # projector, which emits a grid of parallel rays.
            "half_angle_x": 0.0,
            "half_angle_y": 0.0,
            "power": initial_power,
            # The standalone polychromatic field sweep enables one source at a
            # time using this value. It stays separate from power because
            # every non-first source is initially muted with zero analysis rays.
            "sweep_power": sweep_power,
            "layout_rays": int(source.layout_rays),
            "analysis_rays": int(source.analysis_rays),
        },
        "intended_direction": [float(v) for v in direction],
    }
    if fov_angles_deg is not None:
        entry["fov_angles_deg"] = fov_angles_deg
    return entry


def _source_fov_angles_deg(source):
    """Return validated optional FOV metadata for one exported source."""
    if (source.fov_x_deg is None) != (source.fov_y_deg is None):
        raise ValueError(f"Source {source.label!r} needs both fov_x_deg and fov_y_deg, or neither.")
    if source.fov_x_deg is None:
        return None
    return [
        _finite_source_value(source.fov_x_deg, source.label, "fov_x_deg"),
        _finite_source_value(source.fov_y_deg, source.label, "fov_y_deg"),
    ]


def _finite_source_value(value, source_label, field_name):
    """Return one finite source setting with a useful error."""
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(
            f"Source {source_label!r} has invalid {field_name} {value!r}; use a finite number."
        ) from error
    if not np.isfinite(result):
        raise ValueError(
            f"Source {source_label!r} has invalid {field_name} {value!r}; use a finite number."
        )
    return result


def _finite_nonnegative_source_value(value, source_label, field_name):
    """Return one finite non-negative source setting with a useful error."""
    result = _finite_source_value(value, source_label, field_name)
    if result < 0.0:
        raise ValueError(
            f"Source {source_label!r} has invalid {field_name} {value!r}; "
            "use a finite non-negative value."
        )
    return result


def _rounded_source_tilt(value):
    rounded = round(float(value), SOURCE_TILT_DECIMALS)
    return 0.0 if rounded == 0.0 else rounded


def _assign_mirrors_inside_chassis(system, objects, block_indices) -> None:
    """Point every partial mirror at the glass block that encloses it.

    A zero-thickness rectangle inside a refractive volume has to declare which
    volume it is inside, or OpticStudio treats both of its sides as air and the
    mirror picks up refraction it should not have.
    """
    if not block_indices:
        return
    if len(block_indices) > 1:
        raise NotImplementedError(
            f"Export supports one glass block; found {sorted(block_indices)}. "
            "Enclosing-block selection would need per-mirror containment tests."
        )

    (chassis_index,) = block_indices.values()
    mirror_names = {
        element.name for element in system.elements if isinstance(element, PartialMirror)
    }
    for entry in objects:
        if entry["comment"] in mirror_names:
            entry["inside_of"] = chassis_index
