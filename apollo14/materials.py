"""Core Atlas materials and index evaluation in Apollo14's millimeter units.

Project-owned coating tables live in :mod:`apollo14.coating_materials`.  The
module-level compatibility hook below keeps the former import names working
without loading those CSV files during every core Apollo14 import.
"""

import jax.numpy as jnp
from atlas import Material, Materials

from apollo14 import coating_materials

air = Materials.Air
agc_m074 = Materials.AGC_M074

_ATLAS_ALIASES = {
    "air": air,
    "agc_m074": agc_m074,
}
_ATLAS_NAMESPACE_PREFIXES = {
    "moveon_": "moveon",
    "PLD_": "pld",
}


def refractive_index(material: Material, wavelength):
    """Evaluate the real refractive index; Atlas expects wavelengths in meters."""
    return jnp.real(material.compute_nk(jnp.asarray(wavelength) * 1e-3))


def material_from_name(name: str, *, saved_table: dict | None = None) -> Material:
    """Resolve a material with registered project CSVs as the source of truth.

    For other names, ``saved_table`` supplies ``wavelengths_nm``, ``n``, and
    ``k`` samples from a system snapshot. Without a table, use the Atlas
    catalog. Local names and aliases always use their CSV, even when older
    samples are present in a snapshot.
    """
    if name in coating_materials.CUSTOM_MATERIAL_NAMES:
        return coating_materials.custom_material_from_name(name)
    if saved_table is not None:
        return Material.from_nk(
            name,
            saved_table["wavelengths_nm"],
            saved_table["n"],
            saved_table["k"],
            wavelength_unit="nm",
        )
    if name in _ATLAS_ALIASES:
        return _ATLAS_ALIASES[name]
    return _atlas_material_from_name(name)


def _atlas_material_from_name(name: str) -> Material:
    """Resolve Atlas attributes, retaining the full serialized-name check."""
    namespace = Materials
    attribute = name
    for prefix, group in _ATLAS_NAMESPACE_PREFIXES.items():
        if name.startswith(prefix):
            namespace = getattr(Materials, group, None)
            attribute = name.removeprefix(prefix)
            break
    material = (
        getattr(namespace, attribute, None)
        if namespace is not None and not attribute.startswith("_")
        else None
    )
    if not isinstance(material, Material) or material.name != name:
        raise ValueError(f"Unknown Atlas catalog material: {name!r}")
    return material


def __getattr__(name: str) -> Material:
    """Lazily preserve the former custom-material attributes."""
    if name not in coating_materials.CUSTOM_MATERIAL_ATTRIBUTES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    material = getattr(coating_materials, name)
    globals()[name] = material
    return material


def __dir__() -> list[str]:
    """Include lazy compatibility attributes in interactive discovery."""
    return sorted(set(globals()) | set(coating_materials.CUSTOM_MATERIAL_ATTRIBUTES))
