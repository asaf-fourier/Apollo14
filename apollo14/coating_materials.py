"""Project-local material definitions, serialized aliases, and lazy CSV loading.

Each entry in ``_MATERIAL_DEFINITIONS`` owns its Python attribute, serialized
name, data file, and aliases. Lookups and compatibility exports are derived
from these entries. Importing this module reads no tables; each material is
loaded once when first requested.

These CSVs are authoritative for registered materials, including snapshot
replay. Saved samples and Atlas catalog aliases do not override their data.
"""

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path

from atlas import Material

_DATA_DIRECTORY = Path(__file__).parent / "data"


@dataclass(frozen=True)
class _TabulatedMaterialDefinition:
    """One local dispersion table and the saved names that identify it."""

    name: str
    filename: str
    aliases: tuple[str, ...] = ()
    wavelength_unit: str = "nm"

    @cached_property
    def material(self) -> Material:
        return Material.from_nk_file(
            self.name,
            _DATA_DIRECTORY / self.filename,
            wavelength_unit=self.wavelength_unit,
        )


_MATERIAL_DEFINITIONS = {
    "schott_n_basf2": _TabulatedMaterialDefinition(
        name="schott_BASF2",
        filename="schott_n_basf2.csv",
        # Both serialized spellings use this CSV in design, replay, and export.
        aliases=("Schott_N-BASF2",),
    ),
    "balzers_nb2o5": _TabulatedMaterialDefinition(
        name="balzers_Nb2O5",
        filename="balzers_nb2o5.csv",
    ),
    "optowide_al2o3": _TabulatedMaterialDefinition(
        name="Optowide_Al2O3",
        filename="optowide_al2o3.csv",
    ),
    "optowide_nb2o5": _TabulatedMaterialDefinition(
        name="Optowide_Nb2O5",
        filename="optowide_nb2o5.csv",
    ),
    "optowide_sio2": _TabulatedMaterialDefinition(
        name="Optowide_SiO2",
        filename="optowide_sio2.csv",
        aliases=("optowide_sio2",),
    ),
}
_DEFINITIONS_BY_NAME = {
    name: definition
    for definition in _MATERIAL_DEFINITIONS.values()
    for name in (definition.name, *definition.aliases)
}

# Metadata used by the core resolver without loading any dispersion tables.
CUSTOM_MATERIAL_NAMES = frozenset(_DEFINITIONS_BY_NAME)
CUSTOM_MATERIAL_ATTRIBUTES = tuple(_MATERIAL_DEFINITIONS)
# The full dictionary is materialized by __getattr__ only on explicit access.
CUSTOM_MATERIALS_BY_NAME: dict[str, Material]


def custom_material_from_name(name: str) -> Material:
    """Resolve a canonical name or serialized alias to the same cached material."""
    try:
        definition = _DEFINITIONS_BY_NAME[name]
    except KeyError as error:
        raise ValueError(f"Unknown project-local material: {name!r}") from error
    return definition.material


def __getattr__(name: str) -> Material | dict[str, Material]:
    """Preserve direct material imports and the canonical-name dictionary."""
    if name == "CUSTOM_MATERIALS_BY_NAME":
        value = {
            definition.name: definition.material
            for definition in _MATERIAL_DEFINITIONS.values()
        }
    else:
        definition = _MATERIAL_DEFINITIONS.get(name)
        if definition is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        value = definition.material
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """Expose lazy attributes to interactive discovery without loading them."""
    return sorted(set(globals()) | set(__all__))


__all__ = [
    "CUSTOM_MATERIAL_ATTRIBUTES",
    "CUSTOM_MATERIAL_NAMES",
    "CUSTOM_MATERIALS_BY_NAME",
    "custom_material_from_name",
    *CUSTOM_MATERIAL_ATTRIBUTES,
]
