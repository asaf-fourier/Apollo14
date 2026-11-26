"""Perseus combiner system definition — the tuned reference geometry.

Perseus is a tilted, cascaded partial-mirror combiner. This module is the
**single source of truth** for its geometry: the constants below and
:func:`build_perseus_geometry` define the layout (projector tilt + placement,
pantoscopic tilt about the combiner center, mirror core, tuned beam-defining
aperture, and the eye-relief-centered pupil). Both the baked-reflectance
reference :func:`build_perseus_system` and the differentiable
:func:`helios.perseus_params.build_parametrized_perseus` build on it.
``examples/visualize_perseus.py`` draws the system through the optimizer's own
``build_system``, so the optimizer and the visualization can never drift. ``apollo14`` never imports
``helios``.

Conventions (rotations are **counter-clockwise about world-x** ``[1,0,0]``;
``+`` swings toward +z, the eye side; ``0`` is straight down / untilted):

- ``projector_tilt`` leans the emitted beam that far CCW from straight down.
- ``pantoscopic_tilt`` leans the combiner (chassis + mirror stack) that far
  CCW, rotating the whole assembly about the **combiner center**.
- The mirror plane normals sit ``mirror_normal_angle`` off the (untilted)
  combiner normal ``+z``; a top-side ``prism_angle`` wedge is baked into the
  chassis as a z-skew.

Because these are CCW rotations, they apply the *negative* angle to
``geometry.rotate_vectors`` (whose positive angle is right-handed, swinging
toward -z) — matching the visualization exactly.
"""

import math
from typing import NamedTuple

import jax.numpy as jnp
from atlas import Material

from apollo14.combiner import compensated_reflectances
from apollo14.elements.aperture import RectangularAperture
from apollo14.elements.glass_block import GlassBlock, validate_reflectance_table
from apollo14.elements.partial_mirror import (
    DEFAULT_MIRROR_WAVELENGTHS,
    PartialMirror,
)
from apollo14.elements.pupil import RectangularPupil
from apollo14.geometry import (
    compute_local_axes,
    normalize,
    rotate_points,
    rotate_vectors,
)
from apollo14.materials import agc_m074, air
from apollo14.spectral import SpectralTable
from apollo14.system import OpticalSystem
from apollo14.units import deg, mm, nm

# ── Rotation axis / nominal beam ────────────────────────────────────────────

X_AXIS = jnp.array([1.0, 0.0, 0.0])          # pantoscopic / projector tilt axis
STRAIGHT_DOWN = jnp.array([0.0, -1.0, 0.0])  # untilted projector direction

# ── Projector ───────────────────────────────────────────────────────────────

PERSEUS_PROJECTOR_TILT = 13.422 * deg        # CCW about world-x from straight down
PERSEUS_BEAM_WIDTH = 12.0 * mm
PERSEUS_BEAM_HEIGHT = 2.0 * mm

# Emitted beam axis (CCW ⇒ negative angle into the right-handed rotation).
PERSEUS_PROJECTOR_DIRECTION = normalize(
    rotate_vectors(STRAIGHT_DOWN, X_AXIS, -PERSEUS_PROJECTOR_TILT))

# ── Combiner (glass chassis + cascade of tilted partial mirrors) ────────────

PERSEUS_PANTOSCOPIC_TILT = 7.0 * deg         # CCW about world-x, about combiner center
PERSEUS_COMBINER_NORMAL = normalize(
    rotate_vectors(jnp.array([0.0, 0.0, 1.0]), X_AXIS, -PERSEUS_PANTOSCOPIC_TILT))
PERSEUS_NUM_MIRRORS = 8
PERSEUS_PRISM_ANGLE = 10.578 * deg           # top-side wedge (chassis z-skew)
# Mirror plane normal sits this far off the (untilted) combiner normal +z; the
# equivalent mirror tilt from horizontal is 90° − this = 50.289°.
PERSEUS_MIRROR_NORMAL_ANGLE = (90.0 - 50.289) * deg
# The combiner is manufactured from PERSEUS_WAFER_THICKNESS wafers cut at the
# mirror angle.
# Projecting the wafer-normal pitch onto world y gives the mirror-center gap.
PERSEUS_WAFER_THICKNESS = 1 * mm
PERSEUS_WAFER_ANGLE = 39.7 * deg
PERSEUS_MIRROR_Y_SPACING = (
    PERSEUS_WAFER_THICKNESS / math.sin(float(PERSEUS_WAFER_ANGLE)))
PERSEUS_MIRROR_STACK_SPAN = (
    (PERSEUS_NUM_MIRRORS - 1) * PERSEUS_MIRROR_Y_SPACING)
PERSEUS_CHASSIS_Z = 3.0 * mm                 # full chassis depth (z) — "COMBINER_DEPTH"
PERSEUS_MIRROR_Z_EXTENT = 1.5 * mm           # mirror core, centered in the depth
PERSEUS_COMBINER_CENTER = jnp.array([7.0 * mm, 24.0 * mm, 1.6 * mm])
PERSEUS_COMBINER_WIDTH = 16.0 * mm           # chassis x
# Extra index-matched glass ahead of the mirror region, toward the projector.
# The mirror stack and the downstream chassis face stay fixed; only the entry
# side of the chassis is extended.
PERSEUS_PROJECTOR_GLASS_LENGTH = 5.0 * mm
# Perpendicular distance from the chassis top (entry) face — the prism-wedged
# face the projector light enters through, including the extra entry glass —
# to the nearest point of the first (top) mirror, i.e. its upper edge.
PERSEUS_TOP_TO_FIRST_MIRROR = 5.0 * mm
# Combiner (mirror-region) height, derived so the top face sits exactly
# PERSEUS_TOP_TO_FIRST_MIRROR from the first mirror. In the untilted frame the
# top face has outward normal (0, cos p, sin p) (p = prism angle) and passes
# through y = cy + H/2 + L_glass at the rear edge z = cz − Z/2; the first
# mirror is centred at y = cy + span/2 and its upper edge lies a further
# (h_mirror/2)·|cos(p + a)| toward that face (a = mirror normal angle). Hence
#   D = cos p·(H/2 + L_glass − span/2) − sin p·Z/2 − (h_mirror/2)·|cos(p + a)|
# solved for H. The pantoscopic tilt rotates chassis and mirrors together, so it
# does not change D. (tests/test_geometry.py checks D on the built geometry.)
_PRISM_COS = math.cos(float(PERSEUS_PRISM_ANGLE))
_PRISM_SIN = math.sin(float(PERSEUS_PRISM_ANGLE))
_MIRROR_HALF_HEIGHT = (float(PERSEUS_MIRROR_Z_EXTENT)
                       / (2.0 * math.sin(float(PERSEUS_MIRROR_NORMAL_ANGLE))))
_MIRROR_EDGE_REACH = _MIRROR_HALF_HEIGHT * abs(
    math.cos(float(PERSEUS_PRISM_ANGLE) + float(PERSEUS_MIRROR_NORMAL_ANGLE)))
PERSEUS_COMBINER_HEIGHT = float(               # chassis y (holds the stack)
    2.0 * ((PERSEUS_TOP_TO_FIRST_MIRROR
            + _PRISM_SIN * PERSEUS_CHASSIS_Z / 2.0
            + _MIRROR_EDGE_REACH) / _PRISM_COS
           - PERSEUS_PROJECTOR_GLASS_LENGTH)
    + PERSEUS_MIRROR_STACK_SPAN)
# The projector (and its aperture) were laid out at y = 31 mm — 1 mm of air
# above the top face — for a 12 mm-tall combiner. The combiner is centred on
# PERSEUS_COMBINER_CENTER and tilted with it, so a taller combiner raises its
# top face by half the extra height along the tilted axis; move the projector
# by the same vector so it keeps exactly that air clearance. (A fixed y left
# the projector 0.66 mm inside the glass when the height went 12 → 16 mm.)
PERSEUS_PROJECTOR_LAYOUT_COMBINER_HEIGHT = 12.0 * mm
PERSEUS_PROJECTOR_LAYOUT_POSITION = jnp.array([7.0 * mm, 31.0 * mm, 0.6 * mm])
PERSEUS_BASE_LIGHT_POSITION = PERSEUS_PROJECTOR_LAYOUT_POSITION + rotate_vectors(
    jnp.array([0.0, (PERSEUS_COMBINER_HEIGHT - PERSEUS_PROJECTOR_LAYOUT_COMBINER_HEIGHT) / 2.0, 0.0]),
    X_AXIS, -PERSEUS_PANTOSCOPIC_TILT,
)
# The projector and its attached aperture move with the extended entry side,
# retaining exactly the same air clearance they had before the chassis resize.
PERSEUS_PROJECTOR_SIDE_EXTENSION = rotate_vectors(
    jnp.array([0.0, PERSEUS_PROJECTOR_GLASS_LENGTH, 0.0]),
    X_AXIS, -PERSEUS_PANTOSCOPIC_TILT,
)
PERSEUS_LIGHT_POSITION = (
    PERSEUS_BASE_LIGHT_POSITION + PERSEUS_PROJECTOR_SIDE_EXTENSION)
PERSEUS_AR_REFLECTANCE = validate_reflectance_table(
    SpectralTable.constant(
        0.005, jnp.array([380.0, 780.0]) * nm))  # 0.5% residual per face
PERSEUS_BASE_RATIO = 0.05 * 6 / PERSEUS_NUM_MIRRORS   # per-mirror pick-off

# ── Beam-defining aperture (opaque frame with a clear opening) ──────────────
# Oriented parallel to the combiner prism (entry) face; its opening is sized to
# pass every mirror-hitting ray and recentred along its height axis so a tight
# opening sits over the densest band of mirror-hitting rays. Re-checked
# 2026-11-17 for the 12 mm beam: widening the opening from 12 to 14 mm changes
# the eye-plane throughput by < 0.01% (cell-centred rays sit inside the edges).

PERSEUS_APERTURE_OFFSET = 0.2 * mm           # downstream of the projector along the beam
PERSEUS_APERTURE_DROP_Y = 0.6 * mm           # extra drop, straight down the y axis
PERSEUS_APERTURE_HEIGHT_SHIFT = 0.15 * mm    # recentre along the opening's height axis
PERSEUS_APERTURE_OUTER = (14.0 * mm, 6.0 * mm)   # (width, height) opaque frame
PERSEUS_APERTURE_INNER = (12.0 * mm, 3.0 * mm)   # (width, height) clear opening

# ── Target pupil (eyebox detector) ──────────────────────────────────────────
# Fixed in space (not rotated with the combiner); centred on where the reflected
# light lands at the eye-relief plane over the full FOV scan.

PERSEUS_EYE_RELIEF = 16.0 * mm
PERSEUS_PUPIL_OFFSET_X = 0.0 * mm
PERSEUS_PUPIL_CENTER_Y = 21.13 * mm
PERSEUS_PUPIL_WIDTH = 14.0 * mm
PERSEUS_PUPIL_HEIGHT = 18.0 * mm
PERSEUS_EYEBOX_SIZE = 8.0 * mm               # target eyebox (square) at the pupil center

# ── FOV scan (used by examples/optimizer) ───────────────────────────────────
# 10° about world-x, 12° about the in-plane perpendicular axis.
PERSEUS_FOV_AROUND_X = 10.0 * deg
PERSEUS_FOV_AROUND_PROJECTOR_Y = 12.0 * deg


def spacings_for_count(num_mirrors: int,
                       stack_span: float | None = None,
                       ) -> jnp.ndarray:
    """Return equal mirror-center gaps for the manufactured wafer pitch.

    By default every gap is ``PERSEUS_MIRROR_Y_SPACING``. Supplying an explicit
    ``stack_span`` retains the option to repack a chosen number of mirrors into
    a fixed total extent.
    """
    if stack_span is None:
        stack_span = PERSEUS_MIRROR_Y_SPACING * (num_mirrors - 1)
    return jnp.full((num_mirrors - 1,), stack_span / (num_mirrors - 1))


def perseus_design_parameters(*, glass_material: Material,
                              num_mirrors: int = PERSEUS_NUM_MIRRORS,
                              chassis_z: float = PERSEUS_CHASSIS_Z,
                              pantoscopic_tilt: float = PERSEUS_PANTOSCOPIC_TILT,
                              projector_tilt: float = PERSEUS_PROJECTOR_TILT,
                              ) -> dict:
    """The Perseus design-intent parameters, as a JSON-ready dict (mm / deg).

    These are the build inputs — the constants above, plus the per-build
    overrides — that :func:`build_perseus_geometry` turns into world
    coordinates. Saved alongside the resolved geometry so a run records not
    just *where* everything is but *why* (tilts, wafer pitch, clearances).
    Values derived from others are listed under ``"derived"``.
    """
    def length(value) -> float:
        return float(value) / mm

    def angle(value) -> float:
        return float(value) / deg

    def point(value) -> list[float]:
        return [length(component) for component in value]

    return {
        "projector": {
            "tilt_from_straight_down_deg": angle(projector_tilt),
            "tilt_axis": "world +x, counter-clockwise (toward +z / eye side)",
            "beam_width_mm": length(PERSEUS_BEAM_WIDTH),
            "beam_height_mm": length(PERSEUS_BEAM_HEIGHT),
            "layout_position_mm": point(PERSEUS_PROJECTOR_LAYOUT_POSITION),
            "layout_combiner_height_mm": length(PERSEUS_PROJECTOR_LAYOUT_COMBINER_HEIGHT),
        },
        "combiner": {
            "num_mirrors": int(num_mirrors),
            "glass": glass_material.name,
            "center_mm": point(PERSEUS_COMBINER_CENTER),
            "width_x_mm": length(PERSEUS_COMBINER_WIDTH),
            "chassis_depth_z_mm": length(chassis_z),
            "pantoscopic_tilt_deg": angle(pantoscopic_tilt),
            "pantoscopic_tilt_pivot": "combiner center, about world +x, counter-clockwise",
            "prism_angle_deg": angle(PERSEUS_PRISM_ANGLE),
            "mirror_normal_angle_from_z_untilted_deg": angle(PERSEUS_MIRROR_NORMAL_ANGLE),
            "mirror_z_extent_mm": length(PERSEUS_MIRROR_Z_EXTENT),
            "wafer_thickness_mm": length(PERSEUS_WAFER_THICKNESS),
            "wafer_angle_deg": angle(PERSEUS_WAFER_ANGLE),
            "projector_glass_length_mm": length(PERSEUS_PROJECTOR_GLASS_LENGTH),
            "top_to_first_mirror_mm": length(PERSEUS_TOP_TO_FIRST_MIRROR),
            "ar_coating_reflectance": float(PERSEUS_AR_REFLECTANCE.values[0]),
        },
        "aperture": {
            "offset_along_beam_mm": length(PERSEUS_APERTURE_OFFSET),
            "drop_y_mm": length(PERSEUS_APERTURE_DROP_Y),
            "height_shift_mm": length(PERSEUS_APERTURE_HEIGHT_SHIFT),
            "outer_width_height_mm": point(PERSEUS_APERTURE_OUTER),
            "inner_width_height_mm": point(PERSEUS_APERTURE_INNER),
        },
        "pupil": {
            "eye_relief_mm": length(PERSEUS_EYE_RELIEF),
            "eye_relief_reference": "combiner center z + chassis depth / 2 (untilted)",
            "offset_x_mm": length(PERSEUS_PUPIL_OFFSET_X),
            "center_y_mm": length(PERSEUS_PUPIL_CENTER_Y),
            "width_mm": length(PERSEUS_PUPIL_WIDTH),
            "height_mm": length(PERSEUS_PUPIL_HEIGHT),
        },
        "targets": {
            "eyebox_size_mm": length(PERSEUS_EYEBOX_SIZE),
            "fov_around_x_deg": angle(PERSEUS_FOV_AROUND_X),
            "fov_around_projector_y_deg": angle(PERSEUS_FOV_AROUND_PROJECTOR_Y),
        },
        "derived": {
            "mirror_y_spacing_mm": length(PERSEUS_MIRROR_Y_SPACING),
            "mirror_stack_span_mm": length(PERSEUS_MIRROR_Y_SPACING * (num_mirrors - 1)),
            "combiner_height_y_mm": length(PERSEUS_COMBINER_HEIGHT),
            "light_position_mm": point(PERSEUS_LIGHT_POSITION),
        },
    }


class PerseusGeometry(NamedTuple):
    """Fully-placed Perseus geometry — everything except mirror reflectance.

    ``mirror_positions``/``mirror_normal`` already carry the pantoscopic
    tilt; a caller adds :class:`PartialMirror` elements using its own
    reflectance source (baked curve or design-variable curve).
    """
    chassis: GlassBlock
    aperture: RectangularAperture
    pupil: RectangularPupil
    mirror_positions: jnp.ndarray   # (M, 3), tilted
    mirror_normal: jnp.ndarray      # (3,), tilted
    mirror_width: float
    mirror_height: float
    light_position: jnp.ndarray     # (3,) projector location
    light_direction: jnp.ndarray    # (3,) tilted beam axis
    pupil_center: jnp.ndarray       # (3,) pupil center
    glass_material: Material


def build_perseus_geometry(
    *,
    spacings: jnp.ndarray,
    mirror_normal_angle: float = PERSEUS_MIRROR_NORMAL_ANGLE,
    mirror_z_extent: float = PERSEUS_MIRROR_Z_EXTENT,
    combiner_center: jnp.ndarray = PERSEUS_COMBINER_CENTER,
    combiner_width: float = PERSEUS_COMBINER_WIDTH,
    combiner_height: float = PERSEUS_COMBINER_HEIGHT,
    projector_glass_length: float = PERSEUS_PROJECTOR_GLASS_LENGTH,
    chassis_z: float = PERSEUS_CHASSIS_Z,
    prism_angle: float = PERSEUS_PRISM_ANGLE,
    eye_relief: float = PERSEUS_EYE_RELIEF,
    pupil_offset_x: float = PERSEUS_PUPIL_OFFSET_X,
    pupil_center_y: float = PERSEUS_PUPIL_CENTER_Y,
    pupil_width: float = PERSEUS_PUPIL_WIDTH,
    pupil_height: float = PERSEUS_PUPIL_HEIGHT,
    aperture_offset: float = PERSEUS_APERTURE_OFFSET,
    aperture_drop_y: float = PERSEUS_APERTURE_DROP_Y,
    aperture_height_shift: float = PERSEUS_APERTURE_HEIGHT_SHIFT,
    aperture_outer: tuple[float, float] = PERSEUS_APERTURE_OUTER,
    aperture_inner: tuple[float, float] = PERSEUS_APERTURE_INNER,
    light_position: jnp.ndarray = PERSEUS_LIGHT_POSITION,
    pantoscopic_tilt: float = PERSEUS_PANTOSCOPIC_TILT,
    projector_tilt: float = PERSEUS_PROJECTOR_TILT,
    ar_reflectance: SpectralTable = PERSEUS_AR_REFLECTANCE,
    glass_material: Material = agc_m074,
) -> PerseusGeometry:
    """Place every Perseus element, reproducing the visualization exactly.

    ``spacings`` is a ``(M-1,)`` array of mirror-center gaps along y; the
    mirror count ``M`` is inferred from it and the stack is centered on the
    combiner center. All other knobs default to the Perseus constants above.
    Returns a :class:`PerseusGeometry`; reflectance is left to the caller.
    """
    combiner_center = jnp.asarray(combiner_center)
    light_position = jnp.asarray(light_position)

    # Projector beam axis — CCW about world-x from straight down.
    light_direction = normalize(
        rotate_vectors(STRAIGHT_DOWN, X_AXIS, -projector_tilt))

    # Aperture: parallel to the combiner's prism (entry) face — the inward
    # prism-face normal [0, -cos(prism), -sin(prism)] leaned CCW by the
    # pantoscopic tilt. Positioned downstream of the projector along the beam,
    # dropped in y, then recentred along its height axis so the tight opening
    # sits over the densest band of mirror-hitting rays.
    aperture_normal = normalize(rotate_vectors(
        jnp.array([0.0, -math.cos(float(prism_angle)),
                   -math.sin(float(prism_angle))]),
        X_AXIS, -pantoscopic_tilt))
    aperture_height_axis = compute_local_axes(aperture_normal)[1]
    aperture_position = (light_position
                         + aperture_offset * light_direction
                         - jnp.array([0.0, aperture_drop_y, 0.0])
                         + aperture_height_shift * aperture_height_axis)
    aperture = RectangularAperture(
        name="aperture", position=aperture_position, normal=aperture_normal,
        width=aperture_outer[0], height=aperture_outer[1],
        inner_width=aperture_inner[0], inner_height=aperture_inner[1],
    )

    # Mirror plane orientation (untilted): normal sits mirror_normal_angle off
    # the combiner normal (+z). Mirrors span the chassis width in x and only the
    # central mirror-core in z (height = core / sin(angle)).
    angle = float(mirror_normal_angle)
    mirror_normal = jnp.array([0.0, math.sin(angle), math.cos(angle)])
    mirror_width = float(combiner_width)
    mirror_height = float(mirror_z_extent / math.sin(angle))

    # Chassis with the top-side prism baked in as a z-skew wedge.  Its original
    # mirror-holding region remains centered on ``combiner_center``; the extra
    # length is added only on the +y (projector/entry) side so none of the
    # mirrors or downstream eye geometry move.
    z_skew = float(chassis_z * math.tan(float(prism_angle)))
    chassis_height = float(combiner_height + projector_glass_length)
    chassis_center = (combiner_center
                      + jnp.array([0.0, projector_glass_length / 2.0, 0.0]))
    chassis = GlassBlock.create_chassis(
        name="chassis", x=float(combiner_width), y=chassis_height,
        z=float(chassis_z), material=glass_material, z_skew=z_skew,
        coating_reflectance=ar_reflectance,
    ).translate(chassis_center)

    # Mirror centers: consecutive y-gaps from ``spacings``, the stack centered
    # on the combiner center; all share the combiner x/z center (step only in y).
    cumulative_offset = jnp.concatenate(
        [jnp.zeros(1), jnp.cumsum(jnp.asarray(spacings))])  # (M,)
    num_mirrors = cumulative_offset.shape[0]
    stack_span = cumulative_offset[-1]
    top_y = combiner_center[1] + stack_span / 2.0
    mirror_y = top_y - cumulative_offset
    mirror_positions = jnp.stack([
        jnp.full((num_mirrors,), combiner_center[0]),
        mirror_y,
        jnp.full((num_mirrors,), combiner_center[2]),
    ], axis=1)  # (M, 3)

    # Apply the pantoscopic tilt (CCW about world-x) about the combiner center.
    tilt = -pantoscopic_tilt
    chassis = chassis.rotate(X_AXIS, tilt, combiner_center)
    mirror_positions = rotate_points(mirror_positions, X_AXIS, tilt, combiner_center)
    mirror_normal = normalize(rotate_vectors(mirror_normal, X_AXIS, tilt))

    # Pupil — fixed in space, on the eye-relief plane past the front face,
    # centered on where the reflected light lands (not rotated with the stack).
    pupil_center = jnp.array([
        combiner_center[0] + pupil_offset_x,
        pupil_center_y,
        combiner_center[2] + chassis_z / 2.0 + eye_relief,
    ])
    pupil = RectangularPupil(
        name="pupil", position=pupil_center,
        normal=jnp.array([0.0, 0.0, -1.0]),
        width=pupil_width, height=pupil_height,
    )

    return PerseusGeometry(
        chassis=chassis, aperture=aperture, pupil=pupil,
        mirror_positions=mirror_positions, mirror_normal=mirror_normal,
        mirror_width=mirror_width, mirror_height=mirror_height,
        light_position=light_position, light_direction=light_direction,
        pupil_center=pupil_center, glass_material=glass_material,
    )


def build_perseus_system(
    *,
    glass_material: Material,
    num_mirrors: int = PERSEUS_NUM_MIRRORS,
    stack_span: float | None = None,
    base_ratio: float = PERSEUS_BASE_RATIO,
    pantoscopic_tilt: float = PERSEUS_PANTOSCOPIC_TILT,
    projector_tilt: float = PERSEUS_PROJECTOR_TILT,
    chassis_z: float = PERSEUS_CHASSIS_Z,
    **geometry_kwargs,
) -> OpticalSystem:
    """Build the Perseus reference system with baked flat reflectances.

    ``glass_material`` explicitly selects the Atlas chassis material.
    Mirror-center gaps follow the manufactured wafer pitch unless an explicit
    ``stack_span`` is supplied (see :func:`spacings_for_count`). Each mirror
    gets a wavelength-flat,
    Talos-compensated reflectance (``base_ratio / (1 - i·base_ratio)``). Extra
    ``geometry_kwargs`` pass straight through to :func:`build_perseus_geometry`.
    """
    geometry = build_perseus_geometry(
        spacings=spacings_for_count(num_mirrors, stack_span),
        pantoscopic_tilt=pantoscopic_tilt, projector_tilt=projector_tilt,
        chassis_z=chassis_z, glass_material=glass_material, **geometry_kwargs)

    reflectance_table = compensated_reflectances(
        jnp.full_like(DEFAULT_MIRROR_WAVELENGTHS, base_ratio), num_mirrors)

    system = OpticalSystem(env_material=air)
    system.add(geometry.chassis)
    system.add(geometry.aperture)
    for mirror_idx in range(num_mirrors):
        system.add(PartialMirror(
            name=f"mirror_{mirror_idx}",
            position=geometry.mirror_positions[mirror_idx],
            normal=geometry.mirror_normal.copy(),
            width=geometry.mirror_width,
            height=geometry.mirror_height,
            reflectance=reflectance_table[mirror_idx],
            wavelengths=DEFAULT_MIRROR_WAVELENGTHS,
        ))
    system.add(geometry.pupil)
    return system
