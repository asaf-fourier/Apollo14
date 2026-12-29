"""Keep film dispersion intact when writing OpticStudio coating files."""

from io import StringIO
from pathlib import Path

import atlas
import numpy as np
import pytest

from apollo14 import coating_materials
from apollo14.export.zemax.bundle import _write_coating_files
from apollo14.export.zemax.formats.coating import (
    MATE_K_ERROR_TOLERANCE,
    MATE_N_ERROR_TOLERANCE,
    MAX_MATE_POINTS,
    CoatingBlock,
    format_coating_file,
    material_block,
    stack_coating,
)
from apollo14.export.zemax.reporting.zemax_coating_report import write_coating_report
from examples.export_perseus_zemax import build_coatings, build_zemax_coating_report


def _layer(material, thickness_nm=61.773841857910156, refractive_index=None):
    film = atlas.Layer(
        material=material, thickness=thickness_nm, refractive_index=refractive_index
    )
    index = film.index_at(550.0)
    return {
        "material": material.name,
        "thickness_nm": thickness_nm,
        "n": index.real,
        "k": index.imag,
        "refractive_index": refractive_index,
    }


def _read_material(definition):
    return np.loadtxt(StringIO(definition), skiprows=1, comments="!", ndmin=2)


@pytest.mark.parametrize(
    ("attribute", "serialized_name"),
    [
        ("optowide_al2o3", "Optowide_Al2O3"),
        ("optowide_nb2o5", "Optowide_Nb2O5"),
        ("optowide_sio2", "Optowide_SiO2"),
    ],
)
def test_stack_respects_zemax_limit_and_bounds_error_at_every_optowide_source_sample(
    attribute, serialized_name
):
    material = getattr(coating_materials, attribute)
    layer = _layer(material)
    layer["material"] = serialized_name
    # Saved reference indices must not replace any of the CSV's optical data.
    layer.update(n=9.0, k=0.4)
    block = stack_coating("STACK_M0", [layer], (431.0, 654.0))
    definition = next(iter(block.material_definitions.values()))
    actual = _read_material(definition)
    source = np.loadtxt(
        Path(coating_materials.__file__).parent / "data" / f"{attribute}.csv"
    )

    assert 2 <= len(actual) <= MAX_MATE_POINTS
    np.testing.assert_allclose(
        actual[[0, -1], 0] * 1000.0, source[[0, -1], 0], rtol=0, atol=1e-8
    )
    for column, tolerance in [(1, MATE_N_ERROR_TOLERANCE), (2, MATE_K_ERROR_TOLERANCE)]:
        reconstructed = np.interp(source[:, 0] / 1000.0, actual[:, 0], actual[:, column])
        np.testing.assert_allclose(reconstructed, source[:, column], rtol=0, atol=tolerance)
    assert len(np.unique(actual[:, 1])) > 1
    assert f"Source samples: {len(source)}; exported samples: {len(actual)}." in definition
    assert "Maximum absolute interpolation error:" in definition


@pytest.mark.parametrize("point_count", [1, 2, MAX_MATE_POINTS])
def test_material_tables_within_the_limit_keep_all_samples(point_count):
    wavelengths_nm = np.linspace(400.0, 700.0, point_count)
    real = np.linspace(2.1, 1.9, point_count)
    imaginary = np.linspace(0.01, 0.002, point_count)
    actual = _read_material(material_block("FILM", wavelengths_nm, real, imaginary))

    assert len(actual) == point_count
    np.testing.assert_allclose(actual[:, 0] * 1000.0, wavelengths_nm, rtol=0, atol=1e-8)
    np.testing.assert_allclose(actual[:, 1:], np.column_stack((real, imaginary)), atol=1e-11)


def test_reduction_preserves_narrow_absorption_features():
    wavelengths_nm = np.linspace(400.0, 700.0, 1001)
    real = 1.8 + 0.02 * ((wavelengths_nm - 550.0) / 150.0) ** 2
    imaginary = np.zeros_like(real)
    imaginary[517] = 2e-5
    actual = _read_material(material_block("ABSORBING", wavelengths_nm, real, imaginary))

    assert len(actual) <= MAX_MATE_POINTS
    assert actual[:, 2].max() == pytest.approx(imaginary.max(), abs=1e-12)
    for column, source, tolerance in [
        (1, real, MATE_N_ERROR_TOLERANCE),
        (2, imaginary, MATE_K_ERROR_TOLERANCE),
    ]:
        reconstructed = np.interp(wavelengths_nm / 1000.0, actual[:, 0], actual[:, column])
        np.testing.assert_allclose(reconstructed, source, rtol=0, atol=tolerance)


def test_reduction_rejects_data_that_cannot_meet_the_error_budget():
    wavelengths_nm = np.linspace(400.0, 700.0, 241)
    real = 1.5 + 0.1 * (np.arange(len(wavelengths_nm)) % 2)
    with pytest.raises(ValueError, match=r"interpolation-error tolerance.*120-point MATE limit"):
        material_block("OSCILLATING", wavelengths_nm, real, np.zeros_like(real))


def test_file_writer_rejects_an_oversized_material_definition():
    definition = "\n".join([
        "MATE OVERSIZED",
        "! An externally supplied block must still satisfy the file-format limit.",
        *(f"{0.4 + index / 1000.0:.3f} 1.5 0" for index in range(MAX_MATE_POINTS + 1)),
    ])
    block = CoatingBlock("STACK", "COAT STACK\nOVERSIZED 0.05 1", {"OVERSIZED": definition})
    with pytest.raises(ValueError, match="121 wavelength-index points; the MATE limit is 120"):
        format_coating_file([block], "Oversized material")


def test_exported_interpolation_preserves_absorption_and_physical_thickness():
    wavelengths_nm = np.array([400.000123, 475.8, 550.0, 700.0])
    real = np.array([2.2, 2.05, 1.98, 1.9])
    imaginary = np.array([0.018, 0.007, 0.001, 2e-8])
    material = atlas.Material.from_nk(
        "AbsorbingFilm", wavelengths_nm, real, imaginary
    )
    layer = _layer(material)
    block = stack_coating(
        "STACK_M0", [layer], (431.0, 654.0),
        material_resolver={material.name: material}.__getitem__,
    )
    samples = _read_material(next(iter(block.material_definitions.values())))
    # Zemax linearly interpolates n and k separately at traced wavelengths.
    probe_wavelengths = np.array([431.0, 460.0, 525.0, 630.0, 654.0])
    interpolated = (
        np.interp(probe_wavelengths / 1000.0, samples[:, 0], samples[:, 1])
        + 1j * np.interp(probe_wavelengths / 1000.0, samples[:, 0], samples[:, 2])
    )
    expected = (
        np.interp(probe_wavelengths, wavelengths_nm, real)
        + 1j * np.interp(probe_wavelengths, wavelengths_nm, imaginary)
    )
    np.testing.assert_allclose(interpolated, expected, rtol=0, atol=1e-11)
    assert samples[-1, 2] == pytest.approx(2e-8, rel=1e-10)
    _, thickness_um, absolute, *_ = block.definition.splitlines()[1].split()
    assert float(thickness_um) * 1000.0 == pytest.approx(
        layer["thickness_nm"], abs=5e-6
    )
    assert absolute == "1"


@pytest.fixture
def tunable_material(tmp_path):
    low = tmp_path / "low.txt"
    high = tmp_path / "high.txt"
    low.write_text("400 1.7 0.02\n550 1.6 0.01\n700 1.55 0.005\n")
    high.write_text("400 2.1 0.05\n550 1.9 0.02\n700 1.8 0.01\n")
    return atlas.Material.from_tunable_files("RecipeFilm", [low, high])


def test_tunable_films_keep_their_distinct_dispersive_recipes(tunable_material):
    block = stack_coating(
        "STACK_M0",
        [
            _layer(tunable_material, refractive_index=1.7),
            _layer(tunable_material, refractive_index=1.8),
        ],
        (431.0, 654.0),
        material_resolver={tunable_material.name: tunable_material}.__getitem__,
    )
    definitions = list(block.material_definitions.values())
    assert len(definitions) == 2
    low = np.array([[1.7, 0.02], [1.6, 0.01], [1.55, 0.005]])
    high = np.array([[2.1, 0.05], [1.9, 0.02], [1.8, 0.01]])
    for definition, fraction in zip(definitions, [1 / 3, 2 / 3], strict=True):
        samples = _read_material(definition)
        np.testing.assert_allclose(samples[:, 0], [0.4, 0.55, 0.7], atol=1e-12)
        np.testing.assert_allclose(
            samples[:, 1:], low + fraction * (high - low), rtol=2e-6
        )


def test_missing_tunable_recipe_cannot_fall_back_to_reference_index(tunable_material):
    layer = _layer(tunable_material, refractive_index=1.7)
    del layer["refractive_index"]
    with pytest.raises(ValueError, match="requires its saved refractive_index"):
        stack_coating(
            "STACK_M0", [layer], (431.0, 654.0),
            material_resolver={tunable_material.name: tunable_material}.__getitem__,
        )


def test_material_name_collision_does_not_overwrite_a_tunable_recipe(tunable_material):
    with pytest.raises(ValueError, match="Two different definitions"):
        stack_coating(
            "STACK_M0",
            [
                _layer(tunable_material, refractive_index=1.70001),
                _layer(tunable_material, refractive_index=1.70002),
            ],
            (431.0, 654.0),
            material_resolver={tunable_material.name: tunable_material}.__getitem__,
        )


def test_explicitly_constant_material_can_still_be_exported():
    material = atlas.Material.tunable("ConstantFilm")
    block = stack_coating(
        "STACK_M0", [_layer(material, refractive_index=1.8)], (431.0, 654.0),
        material_resolver={material.name: material}.__getitem__,
    )
    samples = _read_material(next(iter(block.material_definitions.values())))
    np.testing.assert_allclose(samples, [[0.431, 1.8, 0], [0.654, 1.8, 0]], rtol=1e-6)


def test_missing_material_cannot_fall_back_to_saved_reference_index():
    layer = {"material": "UnavailableFilm", "thickness_nm": 50, "n": 1.8, "k": 0.0}
    with pytest.raises(ValueError, match="cannot load the dispersion table"):
        stack_coating("STACK_M0", [layer], (431.0, 654.0))


@pytest.mark.parametrize("band", [(350.0, 654.0), (431.0, 2100.0)])
def test_export_rejects_wavelengths_outside_the_material_table(band):
    with pytest.raises(ValueError, match="covers 400-2000 nm"):
        stack_coating("STACK_M0", [_layer(coating_materials.optowide_nb2o5)], band)


def test_mirrors_with_different_bands_share_the_same_reduced_material_table():
    layer = _layer(coating_materials.optowide_al2o3)
    first = stack_coating("STACK_M0", [layer], (431.0, 654.0))
    second = stack_coating("STACK_M1", [layer], (460.0, 630.0))
    assert first.material_definitions == second.material_definitions
    text = format_coating_file([first, second], "Dispersive stack")
    assert text.count("\nMATE ") == 1
    assert text.count("\nCOAT STACK_") == 2


def test_perseus_bundle_writes_both_optowide_dispersion_tables(tmp_path):
    wavelengths_nm = np.array([431.0, 550.0, 654.0])
    materials = (coating_materials.optowide_nb2o5, coating_materials.optowide_al2o3)
    mirrors = [(wavelengths_nm, np.full(3, 0.04))]
    coating_results = {
        0: {
            "layers": [_layer(material) for material in materials],
            "achieved_reflectance": {
                "wavelengths_nm": wavelengths_nm,
                "angles_deg": [10.0, 50.0],
                "values": np.full((3, 2), 0.04),
            },
        }
    }
    blocks, names, notes = build_coatings(mirrors, coating_results)
    _write_coating_files(tmp_path, blocks, "APOLLO14_COATINGS.DAT")
    text = (tmp_path / "APOLLO14_COATINGS.DAT").read_text()
    stack = next(block for block in blocks if block.name == names["stack"]["mirror_0"])
    assert not notes
    assert stack.definition in text
    assert len(stack.material_definitions) == 2
    for definition, material in zip(stack.material_definitions.values(), materials, strict=True):
        assert definition in text
        assert len(_read_material(definition)) <= MAX_MATE_POINTS
        assert f"Source samples: {len(material._wl_m)};" in definition

    report = build_zemax_coating_report(
        mirrors, coating_results, names, {("mirror_0", "front"): "STACK_M0"}
    )
    write_coating_report(report, tmp_path / "out")
    report_directory = tmp_path / "out" / "reports" / "zemax_coating_report"
    csv_paths = sorted(report_directory.glob("*.csv"))
    assert len(csv_paths) == 2
    for csv_path in csv_paths:
        original = next(
            _read_material(definition)
            for name, definition in stack.material_definitions.items()
            if csv_path.stem == name
        )
        reported = np.loadtxt(csv_path, delimiter=",", skiprows=1)
        np.testing.assert_allclose(reported[:, 0], original[:, 0] * 1000.0, atol=1e-8)
        np.testing.assert_allclose(reported[:, 1:], original[:, 1:], rtol=0, atol=1e-11)
