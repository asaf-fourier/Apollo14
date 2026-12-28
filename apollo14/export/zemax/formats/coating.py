"""Write a Zemax coating file (``.DAT``) for the partial-mirror stack.

Apollo14 models a mirror as a scalar reflectance sampled over wavelength and
applied regardless of incidence angle or polarization. A Zemax coating can carry
much more, and stepping up that ladder is the point of exporting at all — each
rung isolates one assumption:

``ideal``
    One number per mirror. Angle- and wavelength-independent, matching the
    tracer's model at a single wavelength. A mismatch here is a geometry or
    bookkeeping bug, not physics.
``flat_table``
    The optimizer's ``R(λ)``, still angle-independent. Isolates spectral effects.
``atlas_table``
    ``R(λ, θ)`` measured off the coating Atlas actually designed. Adds the angle
    dependence the tracer assumes away.
``atlas_stack``
    The physical film stack, so OpticStudio runs its own thin-film calculation
    and resolves s and p separately.

``atlas_table`` writes the saved scalar reflectance into both polarization
columns. ``atlas_stack`` preserves each film's wavelength-dependent ``n(λ)``
and ``k(λ)``, including the selected recipe for tunable films, and lets
OpticStudio resolve s and p separately. Tables exceeding the 120-point MATE
limit are reduced with checked interpolation-error bounds. Material data comes
from the shared registry; the saved layer's reference-wavelength ``n`` and
``k`` only label its entry.

File syntax (OpticStudio coating file)::

    MATE <name>
    <wavelength µm> <n> <k>
    ...

    IDEAL <name> <transmitted intensity> <reflected intensity>

    COAT I.<transmission>

    TABLE <name>
    ANGL <degrees>
    WAVE <µm> <Rs> <Rp> <Ts> <Tp>
    ...

    COAT <name>
    <material> <thickness> <is_absolute>
    ...

Absorption is implied: OpticStudio computes ``A = 1 − R − T`` for ``IDEAL``, and
for ``TABLE`` whatever the four intensities leave over. Wavelengths are in
micrometres and both angles and wavelengths must ascend.
"""

from collections.abc import Callable
from typing import NamedTuple

import atlas
import jax
import numpy as np
from atlas.materials.material import (
    ConstantTunableMaterial,
    TabulatedMaterial,
    TunableMaterial,
)

from apollo14.materials import material_from_name

# Layer thicknesses are written as absolute physical thickness. The alternative
# (is_absolute = 0) expresses thickness in waves at the coating reference
# wavelength, which would silently re-scale Atlas's nanometre designs.
ABSOLUTE_THICKNESS = 1

# Coating wavelengths are micrometres throughout a Zemax coating file, so film
# thicknesses written as absolute values are micrometres too.
NM_PER_UM = 1000.0

# OpticStudio's "Limits on the Amount of Coating Data" specifies this per
# material, independently of TABLE coating wavelength/angle samples:
# https://ansyshelp.ansys.com/public/Views/Secured/Zemax/v252/en/OpticStudio_User_Guide/OpticStudio_Help/topics/Limits_on_the_Amount_of_Coating_Data.html
MAX_MATE_POINTS = 120
MATE_N_ERROR_TOLERANCE = 1e-5
MATE_K_ERROR_TOLERANCE = 1e-7

# Angles padded onto a measured R(λ, θ) table so every incidence angle a ray can
# arrive at has a defined value. The padded rows repeat the nearest computed
# angle — explicit clamping in place of whatever OpticStudio would extrapolate
# from a table covering only the design range.
PAD_ANGLES_DEG = (0.0, 89.0)


class CoatingBlock(NamedTuple):
    """One named coating definition, plus the materials it needs defined."""
    name: str
    definition: str
    material_definitions: dict[str, str]   # material name → MATE block


def _format_wave_row(wavelength_um: float, reflectance: float) -> str:
    """One ``WAVE`` row with s and p set equal and no absorption.

    Atlas designs against unpolarized reflectance, so there is no s/p split to
    export; transmission takes the remainder. A film stack with real absorption
    is better exported via :func:`stack_coating`, where OpticStudio computes the
    split itself.
    """
    reflected = float(np.clip(reflectance, 0.0, 1.0))
    transmitted = 1.0 - reflected
    return (f"WAVE {wavelength_um:.6f} {reflected:.6f} {reflected:.6f} "
            f"{transmitted:.6f} {transmitted:.6f}")


def ideal_coating(name: str, reflectance: float) -> CoatingBlock:
    """A constant reflectance, independent of wavelength and angle."""
    reflected = float(np.clip(reflectance, 0.0, 1.0))
    transmitted = 1.0 - reflected
    definition = (f"IDEAL {name} {transmitted:.6f} {reflected:.6f}")
    return CoatingBlock(name=name, definition=definition,
                        material_definitions={})


def zemax_builtin_ideal_coating(transmission: float) -> CoatingBlock:
    """Register an OpticStudio native ideal coating by transmitted intensity.

    For example, ``COAT I.995`` is OpticStudio's built-in ideal coating with
    99.5% transmission and 0.5% reflection.  The short form still belongs in
    the active coating file, which lets an exported bundle use it alongside
    its custom mirror-coating definitions.
    """
    transmission = float(transmission)
    if not 0.0 <= transmission <= 1.0:
        raise ValueError(
            "A Zemax built-in ideal coating transmission must be between "
            f"zero and one, got {transmission!r}.")

    # OpticStudio omits the leading zero: 0.995 → I.995.  Match the six-digit
    # precision used by ``ideal_coating`` so two records with the same emitted
    # Ideal model receive the same catalog name.
    scaled = round(transmission * 1_000_000)
    if scaled == 1_000_000:
        suffix = "100"
    else:
        suffix = f"{scaled:06d}".rstrip("0") or "0"
    name = f"I.{suffix}"
    return CoatingBlock(name=name, definition=f"COAT {name}",
                        material_definitions={})


def table_coating(name: str, wavelengths_nm, angles_deg, reflectance,
                  *, pad_angles: bool = True) -> CoatingBlock:
    """A tabulated ``R(λ, θ)`` coating.

    ``reflectance`` is indexed ``[wavelength, angle]``. Wavelengths and angles
    are sorted ascending as the format requires; when ``pad_angles`` is set the
    table is extended to 0° and 89° by repeating the nearest computed angle.
    """
    wavelengths_nm = np.asarray(wavelengths_nm, dtype=float)
    angles_deg = np.asarray(angles_deg, dtype=float)
    reflectance = np.asarray(reflectance, dtype=float)

    if reflectance.shape != (wavelengths_nm.size, angles_deg.size):
        raise ValueError(
            f"Coating {name!r}: reflectance shape {reflectance.shape} does not "
            f"match {wavelengths_nm.size} wavelengths × {angles_deg.size} "
            "angles.")

    wavelength_order = np.argsort(wavelengths_nm)
    angle_order = np.argsort(angles_deg)
    wavelengths_nm = wavelengths_nm[wavelength_order]
    angles_deg = angles_deg[angle_order]
    reflectance = reflectance[np.ix_(wavelength_order, angle_order)]

    if pad_angles:
        angles_deg, reflectance = _pad_angle_range(angles_deg, reflectance)

    lines = [f"TABLE {name}"]
    for angle_index, angle in enumerate(angles_deg):
        lines.append(f"ANGL {angle:.6f}")
        for wavelength_index, wavelength_nm in enumerate(wavelengths_nm):
            lines.append(_format_wave_row(
                wavelength_nm / NM_PER_UM,
                reflectance[wavelength_index, angle_index]))

    return CoatingBlock(name=name, definition="\n".join(lines),
                        material_definitions={})


def _pad_angle_range(angles_deg, reflectance):
    """Clamp-extend an angle grid to the full 0°–89° range."""
    low_pad, high_pad = PAD_ANGLES_DEG
    padded_angles = list(angles_deg)
    padded_columns = [reflectance[:, index]
                      for index in range(angles_deg.size)]

    if angles_deg[0] > low_pad:
        padded_angles.insert(0, low_pad)
        padded_columns.insert(0, reflectance[:, 0])
    if angles_deg[-1] < high_pad:
        padded_angles.append(high_pad)
        padded_columns.append(reflectance[:, -1])

    return np.array(padded_angles), np.stack(padded_columns, axis=1)


def flat_table_coating(name: str, wavelengths_nm, reflectance) -> CoatingBlock:
    """A tabulated ``R(λ)`` replicated across all angles.

    Reproduces Apollo14's own model: the spectral shape the optimizer produced,
    applied at every incidence angle.
    """
    wavelengths_nm = np.asarray(wavelengths_nm, dtype=float)
    reflectance = np.asarray(reflectance, dtype=float).reshape(-1, 1)
    angles_deg = np.array(PAD_ANGLES_DEG, dtype=float)
    replicated = np.repeat(reflectance, angles_deg.size, axis=1)
    return table_coating(name, wavelengths_nm, angles_deg, replicated,
                         pad_angles=False)


def material_block(material_name: str, wavelengths_nm, index_real,
                   index_imaginary) -> str:
    """Write a bounded-error ``MATE`` table with at most 120 rows.

    OpticStudio linearly interpolates both n and k between these rows, matching
    Atlas's tabulated-material model. Keep short tables unchanged. For larger
    tables, retain both endpoints and add the source knot with the largest
    normalized interpolation error until the point budget is exhausted.

    Validate the serialized table over the entire source wavelength range.
    The difference between two piecewise-linear curves reaches its maximum at
    a knot of either curve, so no dense-grid approximation is needed. Reject
    curves that exceed the n or k tolerance instead of silently losing detail.
    """
    wavelengths_nm = np.asarray(wavelengths_nm, dtype=float)
    index_real = np.asarray(index_real, dtype=float)
    index_imaginary = np.asarray(index_imaginary, dtype=float)
    if (
        wavelengths_nm.ndim != 1
        or wavelengths_nm.size == 0
        or index_real.shape != wavelengths_nm.shape
        or index_imaginary.shape != wavelengths_nm.shape
    ):
        raise ValueError(
            f"Coating material {material_name!r} requires matching nonempty "
            "one-dimensional wavelength, n, and k tables."
        )
    if (
        not np.all(np.isfinite(wavelengths_nm))
        or not np.all(wavelengths_nm > 0)
        or not np.all(np.diff(wavelengths_nm) > 0)
    ):
        raise ValueError(
            f"Coating material {material_name!r} wavelengths must be finite, "
            "positive, and strictly increasing."
        )
    if not np.all(np.isfinite(index_real)) or not np.all(np.isfinite(index_imaginary)):
        raise ValueError(
            f"Coating material {material_name!r} has non-finite n or k samples."
        )

    selected = _material_sample_indices(wavelengths_nm, index_real, index_imaginary)
    rows = [
        f"{wavelength / NM_PER_UM:.12g} {real:.12g} {imaginary:.12g}"
        for wavelength, real, imaginary in zip(
            wavelengths_nm[selected], index_real[selected], index_imaginary[selected],
            strict=True,
        )
    ]
    emitted = np.array([list(map(float, row.split())) for row in rows])
    emitted_wavelengths_nm = emitted[:, 0] * NM_PER_UM
    if not np.all(np.diff(emitted_wavelengths_nm) > 0):
        raise ValueError(
            f"Coating material {material_name!r} has wavelengths that coincide "
            "at the coating file's numeric precision."
        )
    probes = np.union1d(wavelengths_nm, emitted_wavelengths_nm)
    errors = [
        float(np.max(np.abs(
            np.interp(probes, emitted_wavelengths_nm, emitted[:, column])
            - np.interp(probes, wavelengths_nm, source_values)
        )))
        for column, source_values in ((1, index_real), (2, index_imaginary))
    ]
    if errors[0] > MATE_N_ERROR_TOLERANCE or errors[1] > MATE_K_ERROR_TOLERANCE:
        raise ValueError(
            f"Coating material {material_name!r} exceeds the interpolation-error "
            f"tolerance with the {MAX_MATE_POINTS}-point MATE limit: "
            f"n error {errors[0]:.9g} (allowed {MATE_N_ERROR_TOLERANCE:g}), "
            f"k error {errors[1]:.9g} (allowed {MATE_K_ERROR_TOLERANCE:g})."
        )
    lines = [
        f"MATE {material_name}",
        f"! Source samples: {wavelengths_nm.size}; exported samples: {len(rows)}.",
        f"! Maximum absolute interpolation error: n={errors[0]:.9g}; k={errors[1]:.9g}.",
        *rows,
    ]
    return "\n".join(lines)


def _material_sample_indices(wavelengths_nm, index_real, index_imaginary):
    """Select source knots using separate accuracy budgets for n and k."""
    if wavelengths_nm.size <= MAX_MATE_POINTS:
        return np.arange(wavelengths_nm.size)
    selected = [0, wavelengths_nm.size - 1]
    while len(selected) < MAX_MATE_POINTS:
        errors = np.maximum(
            np.abs(np.interp(
                wavelengths_nm, wavelengths_nm[selected], index_real[selected]
            ) - index_real) / MATE_N_ERROR_TOLERANCE,
            np.abs(np.interp(
                wavelengths_nm, wavelengths_nm[selected], index_imaginary[selected]
            ) - index_imaginary) / MATE_K_ERROR_TOLERANCE,
        )
        worst_index = int(np.argmax(errors))
        if errors[worst_index] == 0.0:
            break
        selected.append(worst_index)
        selected.sort()
    return np.array(selected)


def _material_samples(material: atlas.Material, refractive_index,
                      wavelength_range_nm) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Retain tabulated knots, evaluating tunable recipes on their source grid."""
    if isinstance(material, TabulatedMaterial):
        # The original Python samples avoid rounding the source CSV through
        # JAX's default float32 arrays before writing the Zemax file.
        return (
            np.asarray(material._wl_m, dtype=float) * 1e9,
            np.asarray(material._n, dtype=float),
            np.asarray(material._k, dtype=float),
        )

    if not isinstance(material, (TunableMaterial, ConstantTunableMaterial)):
        raise ValueError(
            f"Coating material {material.name!r} has no supported source table "
            f"({type(material).__name__})."
        )
    if refractive_index is None or not np.isfinite(float(refractive_index)):
        raise ValueError(
            f"Tunable coating material {material.name!r} requires its saved "
            "refractive_index recipe parameter; reference n/k values are insufficient."
        )

    if isinstance(material, TunableMaterial):
        wavelengths_m = np.asarray(material._sample_wl_m, dtype=float)
    else:
        # Only a material explicitly defined as wavelength-independent uses
        # constant samples. Never infer that from a saved layer's scalar n/k.
        wavelengths_m = np.unique(wavelength_range_nm) * 1e-9

    indices = np.asarray(jax.vmap(
        lambda wavelength: material.compute_nk(
            wavelength, n_param=float(refractive_index)
        )
    )(wavelengths_m))
    return wavelengths_m * 1e9, indices.real, indices.imag


def stack_coating(name: str, layers, wavelength_range_nm,
                  material_prefix: str = "A14", *,
                  material_resolver: Callable[[str], atlas.Material] = material_from_name
                  ) -> CoatingBlock:
    """A physical film stack with wavelength-dependent material tables.

    ``layers`` are Atlas layer dicts (``material``, ``thickness_nm``, ``n``,
    ``k``, and ``refractive_index`` for tunable films) in design order. The
    reference n/k values identify the catalog entry; optical constants come
    from the resolved material. Custom callers may supply a resolver for
    materials outside the shared registry.

    Retain the full source wavelength range, reducing large tables to the MATE
    point limit with checked errors. A material has the same definition in
    every stack, even if their design bands differ. Reject missing data,
    insufficient coverage, or excessive reduction error.
    """
    wavelength_range_nm = np.asarray(wavelength_range_nm, dtype=float)
    if (
        wavelength_range_nm.shape != (2,)
        or not np.all(np.isfinite(wavelength_range_nm))
        or not np.all(wavelength_range_nm > 0)
        or wavelength_range_nm[0] > wavelength_range_nm[1]
    ):
        raise ValueError(f"Coating {name!r} requires a valid wavelength range in nm.")

    material_definitions: dict[str, str] = {}
    layer_lines = [f"COAT {name}"]

    for layer_index, layer in enumerate(layers):
        try:
            material = material_resolver(layer["material"])
        except (AttributeError, FileNotFoundError, ValueError) as error:
            raise ValueError(
                f"Coating {name!r}, layer {layer_index + 1}: cannot load the "
                f"dispersion table for {layer['material']!r}. Register its data "
                "in apollo14.coating_materials or supply a material_resolver."
            ) from error
        wavelengths_nm, real_samples, imaginary_samples = _material_samples(
            material, layer.get("refractive_index"), wavelength_range_nm
        )
        index_real = float(layer["n"])
        index_imaginary = float(layer["k"])
        thickness_nm = float(layer["thickness_nm"])
        material_name = _material_name(
            material_prefix, layer["material"], index_real, index_imaginary)

        definition = material_block(
            material_name, wavelengths_nm, real_samples, imaginary_samples
        )
        if wavelengths_nm.size > 1 and (
            wavelength_range_nm[0] < wavelengths_nm[0] - 1e-6
            or wavelength_range_nm[1] > wavelengths_nm[-1] + 1e-6
        ):
            raise ValueError(
                f"Coating material {material.name!r} covers "
                f"{wavelengths_nm[0]:g}-{wavelengths_nm[-1]:g} nm, "
                f"but coating {name!r} requires "
                f"{wavelength_range_nm[0]:g}-{wavelength_range_nm[1]:g} nm."
            )
        existing = material_definitions.get(material_name)
        if existing is not None and existing != definition:
            raise ValueError(
                f"Two different definitions for coating material {material_name!r}."
            )
        material_definitions[material_name] = definition
        layer_lines.append(
            f"{material_name} {thickness_nm / NM_PER_UM:.8f} "
            f"{ABSOLUTE_THICKNESS}"
            f"   ! layer {layer_index + 1}: {layer['material']}, "
            f"{thickness_nm:.2f} nm")

    return CoatingBlock(name=name, definition="\n".join(layer_lines),
                        material_definitions=material_definitions)


def _material_name(prefix: str, material: str, index_real: float,
                   index_imaginary: float) -> str:
    """A catalog-safe name that keeps distinct indices distinct.

    The real index is encoded to three decimals, finer than the 0.005 tolerance
    Atlas tunes within; the extinction coefficient to six, since real film ``k``
    values run down to ~1e-5 and a coarser encoding would map two genuinely
    different films onto one name. A residual collision is still caught by
    :func:`format_coating_file`, which refuses to merge one name onto two
    definitions.
    """
    stem = "".join(character for character in material
                   if character.isalnum())[:10].upper()
    absorption = ("" if index_imaginary <= 0
                  else f"K{round(index_imaginary * 1e6):06d}")
    return f"{prefix}_{stem}_{round(index_real * 1000):04d}{absorption}"


def format_coating_file(blocks, title: str) -> str:
    """Assemble coating blocks into one coating file.

    Materials are emitted ahead of every coating that references them, which is
    the order the file format expects.
    """
    blocks = list(blocks)

    material_definitions: dict[str, str] = {}
    for block in blocks:
        for material_name, definition in block.material_definitions.items():
            sample_count = sum(
                bool(line.partition("!")[0].strip())
                for line in definition.splitlines()
            ) - 1  # Exclude the MATE header.
            if sample_count > MAX_MATE_POINTS:
                raise ValueError(
                    f"Coating material {material_name!r} has {sample_count} "
                    f"wavelength-index points; the MATE limit is {MAX_MATE_POINTS}."
                )
            existing = material_definitions.get(material_name)
            if existing is not None and existing != definition:
                raise ValueError(
                    f"Two different definitions for coating material "
                    f"{material_name!r}.")
            material_definitions[material_name] = definition

    lines = [f"! {title}",
             "! Generated by apollo14.export — do not edit by hand.",
             "! Wavelengths in micrometres; layer thicknesses absolute (µm).",
             "! Film materials retain wavelength-dependent n(lambda), k(lambda).",
             f"! MATE tables use at most {MAX_MATE_POINTS} points; interpolation errors are recorded below.",
             ""]

    if material_definitions:
        lines.append("! ── Film materials ──")
        for material_name in sorted(material_definitions):
            lines.append(material_definitions[material_name])
            lines.append("")

    lines.append("! ── Coatings ──")
    for block in blocks:
        lines.append(block.definition)
        lines.append("")

    return "\n".join(lines)
