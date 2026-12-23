"""Atlas materials and index evaluation in Apollo14's millimeter units."""

import jax.numpy as jnp
from atlas import Material, Materials

air = Materials.Air
agc_m074 = Materials.AGC_M074


def refractive_index(material: Material, wavelength):
    """Evaluate the real refractive index; Atlas expects wavelengths in meters."""
    return jnp.real(material.compute_nk(jnp.asarray(wavelength) * 1e-3))


def material_from_name(name: str) -> Material:
    """Resolve a serialized Atlas material name (``Material.name``) to the catalog entry.

    Legacy Apollo14 aliases and the ``moveon_`` / ``PLD_`` prefixes resolve
    directly; any other name (e.g. ``Schott_N-BASF2``, ``Optowide_Nb2O5``,
    ``Balzers_Al2O3``) is looked up by its ``.name`` across the catalog.
    """
    aliases = {"air": air, "agc_m074": agc_m074}
    if name in aliases:
        return aliases[name]
    namespace = Materials
    attribute = name
    for prefix, group in (("moveon_", "moveon"), ("PLD_", "pld")):
        if name.startswith(prefix):
            namespace = getattr(Materials, group)
            attribute = name.removeprefix(prefix)
            break
    material = getattr(namespace, attribute, None) if not attribute.startswith("_") else None
    if isinstance(material, Material) and material.name == name:
        return material
    material = _catalog_by_name().get(name)
    if material is None:
        raise ValueError(f"Unknown Atlas catalog material: {name!r}")
    return material


def _catalog_by_name() -> dict[str, Material]:
    """Every loadable catalog material, keyed by its ``.name`` (built once).

    Catalog entries load lazily from data files; an entry whose file is
    missing from the installed Atlas (e.g. ``pld.Al2O3_IR``) is skipped rather
    than breaking every other lookup.
    """
    global _CATALOG_BY_NAME
    if _CATALOG_BY_NAME is None:
        catalog = {}
        for group_name in dir(Materials):
            if group_name.startswith("_"):
                continue
            try:
                group = getattr(Materials, group_name)
            except Exception:  # a broken entry must not hide the rest
                continue
            if isinstance(group, Material):
                catalog.setdefault(group.name, group)
                continue
            for attribute in dir(group):
                if attribute.startswith("_"):
                    continue
                try:
                    candidate = getattr(group, attribute)
                except Exception:  # e.g. a data file missing from Atlas
                    continue
                if isinstance(candidate, Material):
                    catalog.setdefault(candidate.name, candidate)
        _CATALOG_BY_NAME = catalog
    return _CATALOG_BY_NAME


_CATALOG_BY_NAME: dict[str, Material] | None = None
