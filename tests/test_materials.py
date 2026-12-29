"""Atlas integration: wavelength units, dispersion, and JAX preparation."""

import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from atlas import Material, Materials

import apollo14.materials as core_materials
from apollo14 import coating_materials
from apollo14.materials import agc_m074, air, material_from_name, refractive_index
from apollo14.perseus import build_perseus_geometry, build_perseus_system
from apollo14.route import build_route
from apollo14.system import OpticalSystem
from apollo14.trace import prepare_route
from apollo14.units import nm
from helios.combiner_params import CombinerParams
from helios.perseus_params import build_parametrized_perseus


def test_atlas_index_converts_millimeters_to_meters():
    glass = Material.from_nk("test glass", [400, 600], [1.7, 1.5], [0.01, 0.02])
    wavelengths = jnp.array([400, 500, 600]) * nm
    indices = jax.jit(lambda wl: refractive_index(glass, wl))(wavelengths)
    np.testing.assert_allclose(indices, [1.7, 1.6, 1.5], rtol=1e-6)
    assert not jnp.iscomplexobj(indices)


def test_custom_atlas_glass_is_used_by_perseus_and_prepared_routes():
    glass = Material.from_nk("custom glass", [400, 600], [1.7, 1.5], [0, 0])
    geometry = build_perseus_geometry(spacings=jnp.array([2.0]), glass_material=glass)
    assert geometry.glass_material is glass
    assert geometry.chassis.material is glass
    system = OpticalSystem()
    system.add(geometry.chassis)
    route = build_route(system, [("chassis", "back"), ("chassis", "front")])
    indices = jax.jit(jax.vmap(lambda wl: prepare_route(route, wl).segments[0].n2))(
        jnp.array([400, 500, 600]) * nm
    )
    np.testing.assert_allclose(indices, [1.7, 1.6, 1.5], rtol=1e-6)
    prepared = prepare_route(route, 500 * nm)
    np.testing.assert_allclose(prepared.segments[1].n1, 1.6, rtol=1e-6)
    np.testing.assert_allclose(prepared.segments[1].n2, refractive_index(air, 500 * nm), rtol=1e-6)


def test_serialized_atlas_and_legacy_material_names():
    catalog_materials = [
        air,
        agc_m074,
        Materials.moveon.MR10,
        Materials.moveon.TiO2,
        Materials.moveon.SiO2,
    ]
    pld_catalog = getattr(Materials, "pld", None)
    if pld_catalog is not None:
        catalog_materials.extend((pld_catalog.TiO2, pld_catalog.Al2O3))

    for material in catalog_materials:
        assert material_from_name(material.name) is material

    if pld_catalog is None:
        with pytest.raises(ValueError, match="Unknown Atlas catalog material"):
            material_from_name("PLD_TiO2")
    assert material_from_name("air") is air
    assert material_from_name("agc_m074") is agc_m074


@pytest.mark.parametrize(
    ("attribute", "serialized_name"),
    [
        ("schott_n_basf2", "schott_BASF2"),
        ("schott_n_basf2", "Schott_N-BASF2"),
        ("balzers_nb2o5", "balzers_Nb2O5"),
        ("optowide_al2o3", "Optowide_Al2O3"),
        ("optowide_nb2o5", "Optowide_Nb2O5"),
        ("optowide_sio2", "Optowide_SiO2"),
    ],
)
def test_local_material_names_and_compatibility_imports_share_instances(
    attribute, serialized_name
):
    material = getattr(coating_materials, attribute)

    assert material_from_name(serialized_name) is material
    assert coating_materials.custom_material_from_name(serialized_name) is material
    assert getattr(core_materials, attribute) is material
    assert coating_materials.CUSTOM_MATERIALS_BY_NAME[material.name] is material


def test_local_material_tables_load_only_once_when_requested():
    # A separate process avoids previously imported material attributes masking
    # eager CSV loads or duplicate instances across the compatibility imports.
    code = dedent("""\
        from pathlib import Path
        from unittest.mock import patch

        import atlas

        original_loader = atlas.Material.from_nk_file
        data_directory = Path.cwd() / "apollo14" / "data"
        loaded = []

        def record_load(name, path, **kwargs):
            if Path(path).parent == data_directory:
                loaded.append(name)
            return original_loader(name, path, **kwargs)

        with patch.object(atlas.Material, "from_nk_file", side_effect=record_load):
            import apollo14.materials as core
            from apollo14 import coating_materials as local

            assert "schott_n_basf2" in dir(core)
            assert "balzers_nb2o5" in dir(local)
            assert "optowide_al2o3" in dir(core)
            assert "optowide_al2o3" in dir(local)
            assert "optowide_nb2o5" in dir(core)
            assert "optowide_nb2o5" in dir(local)
            assert "optowide_sio2" in dir(core)
            assert "optowide_sio2" in dir(local)
            assert "CUSTOM_MATERIALS_BY_NAME" in dir(local)
            assert loaded == []

            glass = core.material_from_name("Schott_N-BASF2")
            assert loaded == ["schott_BASF2"]
            assert local.custom_material_from_name(glass.name) is glass
            from apollo14.coating_materials import schott_n_basf2
            from apollo14.materials import schott_n_basf2 as legacy_glass
            assert glass is schott_n_basf2 is legacy_glass
            assert loaded == [glass.name]

            # Explicit access to the old dictionary loads the remaining tables.
            catalog = local.CUSTOM_MATERIALS_BY_NAME
            assert catalog is local.CUSTOM_MATERIALS_BY_NAME
            assert catalog[glass.name] is glass
            assert catalog[local.balzers_nb2o5.name] is local.balzers_nb2o5
            assert catalog[local.optowide_al2o3.name] is local.optowide_al2o3
            assert catalog[local.optowide_nb2o5.name] is local.optowide_nb2o5
            assert catalog[local.optowide_sio2.name] is local.optowide_sio2
            assert core.balzers_nb2o5 is local.balzers_nb2o5
            assert core.optowide_al2o3 is local.optowide_al2o3
            assert core.optowide_nb2o5 is local.optowide_nb2o5
            assert core.optowide_sio2 is local.optowide_sio2
            assert set(catalog) == {
                glass.name, local.balzers_nb2o5.name,
                local.optowide_al2o3.name, local.optowide_nb2o5.name,
                local.optowide_sio2.name
            }
            assert loaded == [
                glass.name, local.balzers_nb2o5.name,
                local.optowide_al2o3.name, local.optowide_nb2o5.name,
                local.optowide_sio2.name
            ]
        """)
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("name", ["unknown_glass", "__dict__", "moveon___dict__"])
def test_unknown_material_names_remain_errors(name):
    with pytest.raises(ValueError, match="Unknown Atlas catalog material"):
        material_from_name(name)
    with pytest.raises(ValueError, match="Unknown project-local material"):
        coating_materials.custom_material_from_name(name)


@pytest.mark.parametrize("module", [core_materials, coating_materials])
def test_unknown_material_attributes_raise_attribute_error(module):
    with pytest.raises(AttributeError, match="has no attribute"):
        _ = module.unknown_material


@pytest.mark.parametrize("parametrized", [False, True])
def test_system_builders_require_and_propagate_explicit_atlas_glass(parametrized):
    params = CombinerParams.initial(num_mirrors=3)
    if parametrized:
        with pytest.raises(TypeError, match="glass_material"):
            build_parametrized_perseus(params)
        system = build_parametrized_perseus(params, glass_material=Materials.moveon.MR10)
    else:
        with pytest.raises(TypeError, match="glass_material"):
            build_perseus_system(num_mirrors=3)
        system = build_perseus_system(num_mirrors=3, glass_material=Materials.moveon.MR10)
    glass = Materials.moveon.MR10
    assert system.resolve(("chassis", "back"))._block_material is glass
    assert system.resolve(("chassis", "front"))._block_material is glass
    route = build_route(system, [("chassis", "back"), ("chassis", "front")])
    wavelengths = jnp.array([450.0, 550.0, 650.0]) * nm
    indices = jax.jit(jax.vmap(lambda wl: prepare_route(route, wl).segments[0].n2))(
        wavelengths
    )
    np.testing.assert_allclose(indices, jnp.real(glass.compute_nk(wavelengths * 1e-3)),
                               rtol=1e-6)
