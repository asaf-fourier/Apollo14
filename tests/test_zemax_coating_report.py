"""Tests for physical coating recipes and exported material dispersion."""

import csv
import json
import re
import shutil
import subprocess
import sys

import pytest

from apollo14.export.zemax.bundle import _write_generated_scripts
from apollo14.export.zemax.reporting.html_plotting import REPORT_LAYOUT_VERSION
from apollo14.export.zemax.reporting.position_space_analysis import write_position_space_index
from apollo14.export.zemax.reporting.zemax_coating_materials import (
    MATERIAL_PLOT_SCRIPT,
    read_coating_materials,
)
from apollo14.export.zemax.reporting.zemax_coating_report import (
    normalize_coating_report,
    write_coating_report,
)


def _report_spec():
    return {
        "report_name": "zemax_coating_report",
        "title": "Perseus mirror coating stacks",
        "coating_file": "APOLLO14_COATINGS.DAT",
        "mirrors": [
            {
                "index": 0,
                "name": "mirror_0",
                "face_coatings": [
                    {"face": "front", "coating_name": "STACK_M0"},
                ],
                "stack_coating_name": "STACK_M0",
                "layers": [
                    {"material": "moveon_SiO2", "thickness_nm": 62.04919815},
                    {"material": "moveon_TiO2", "thickness_nm": 25.20490646},
                ],
            },
            {
                "index": 1,
                "name": "mirror_1",
                "face_coatings": [
                    {"face": "front", "coating_name": "FLAT_M1"},
                ],
                "stack_coating_name": None,
                "layers": [],
            },
        ],
    }


def test_coating_report_writes_mirror_layer_tables_and_index_link(tmp_path):
    index_record = write_coating_report(_report_spec(), tmp_path)

    assert index_record == {
        "report_name": "zemax_coating_report",
        "title": "Perseus mirror coating stacks",
        "html": "reports/zemax_coating_report/index.html",
        "detail": "Layer recipes and refractive-index data from APOLLO14_COATINGS.DAT",
    }
    page = (tmp_path / "reports" / "zemax_coating_report" / "index.html").read_text()
    assert f'data-apollo14-report-layout="{REPORT_LAYOUT_VERSION}"' in page
    assert "Mirror 0 — mirror_0" in page
    assert "Mirror 1 — mirror_1" in page
    assert "front: <code>STACK_M0</code>" in page
    assert "<th>Layer</th><th>Thickness (nm)</th><th>Material</th>" in page
    assert "62.05" in page
    assert "25.20" in page
    assert "moveon_SiO2" in page
    assert "moveon_TiO2" in page
    assert "No physical film stack was exported for this mirror." in page
    assert "All Zemax results" not in page
    assert 'href="position_space_index.html"' not in page
    assert 'href="../../../APOLLO14_COATINGS.DAT"' in page
    assert "Material data unavailable" in page
    assert "was not found beside the bundle" in page

    write_position_space_index(tmp_path, [], derived_reports=[index_record])
    index_page = (tmp_path / "position_space_index.html").read_text()
    assert 'href="reports/zemax_coating_report/index.html" target="report-frame"' in index_page
    assert "Layer recipes and refractive-index data from APOLLO14_COATINGS.DAT" in index_page


def test_coating_report_requires_layers_only_for_a_named_physical_stack():
    specification = _report_spec()
    specification["mirrors"][0]["stack_coating_name"] = None

    with pytest.raises(ValueError, match="has layers but no physical stack"):
        normalize_coating_report(specification)


def _write_material_file(directory):
    path = directory / "APOLLO14_COATINGS.DAT"
    path.write_text(
        "! Exported values, not the saved reference-index metadata.\n"
        "MATE A14_SIO2_1460\n"
        "0.400123456 1.5 0\n"
        "0.55 1.46 0\n"
        "0.7 1.44 0\n"
        "\nMATE A14_TIO2_2100\n"
        "0.4 2.3 0.02\n"
        "0.55 2.1 0.01\n"
        "0.7 1.9 2e-8\n"
        "\nMATE UNUSED\n"
        "0.55 9 0\n"
        "\nCOAT STACK_M0\n"
        "A14_SIO2_1460 0.06204920 1 ! layer 1\n"
        "A14_TIO2_2100 0.02520491 1 ! layer 2\n"
        "\nCOAT I.995\n"
        "\nTABLE FLAT_M1\n"
        "ANGL 0\n"
        "WAVE 0.55 0.04 0.04 0.96 0.96\n",
        encoding="utf-8",
    )
    return path


def _material_payload(page):
    match = re.search(
        r'<script id="coating-material-data" type="application/json">(.*?)</script>',
        page,
        re.DOTALL,
    )
    assert match is not None
    return json.loads(match.group(1))


def test_report_material_graphs_tables_csvs_and_layer_links_use_exported_samples(tmp_path):
    _write_material_file(tmp_path)
    output = tmp_path / "out"
    write_coating_report(_report_spec(), output)
    report_directory = output / "reports" / "zemax_coating_report"
    page = (report_directory / "index.html").read_text()
    materials = _material_payload(page)["materials"]

    assert [material["name"] for material in materials] == ["moveon_SiO2", "moveon_TiO2"]
    assert materials[0]["samples"] == [[400.123456, 1.5, 0], [550, 1.46, 0], [700, 1.44, 0]]
    assert materials[1]["samples"] == [[400, 2.3, 0.02], [550, 2.1, 0.01], [700, 1.9, 2e-8]]
    assert page.count('<svg viewBox=') == 4
    assert "Wavelength (nm)" in page
    assert "Refractive index n" in page
    assert "Extinction coefficient k" in page
    assert "The exported k is zero at every sample." in page
    assert '<a href="#coating-material-1">moveon_SiO2</a>' in page
    assert '<a href="#coating-material-2">moveon_TiO2</a>' in page
    assert "UNUSED" not in page
    assert "https://" not in page
    for material in materials:
        with (report_directory / material["csv_name"]).open(newline="") as stream:
            reader = csv.reader(stream)
            assert next(reader) == ["wavelength_nm", "n", "k"]
            assert [list(map(float, row)) for row in reader] == material["samples"]
        assert f'href="{material["csv_name"]}" download' in page
        assert "RI table — all 3 exported samples" in page


def test_report_refresh_reads_changed_mate_values_from_the_coating_file(tmp_path):
    path = _write_material_file(tmp_path)
    output = tmp_path / "out"
    write_coating_report(_report_spec(), output)
    path.write_text(path.read_text().replace("0.55 1.46 0", "0.55 1.49 0.003"))
    write_coating_report(_report_spec(), output)
    page = (output / "reports" / "zemax_coating_report" / "index.html").read_text()
    assert _material_payload(page)["materials"][0]["samples"][1] == [550, 1.49, 0.003]


def test_material_recipes_with_the_same_display_name_keep_separate_tables(tmp_path):
    path = _write_material_file(tmp_path)
    specification = _report_spec()
    for layer in specification["mirrors"][0]["layers"]:
        layer["material"] = "Tunable film"
    materials, links = read_coating_materials(path, specification["mirrors"])
    assert len(materials) == 2
    assert materials[0]["name"] == materials[1]["name"] == "Tunable film"
    assert materials[0]["samples"] != materials[1]["samples"]
    assert materials[0]["csv_name"] != materials[1]["csv_name"]
    assert len(set(links["STACK_M0"])) == 2


@pytest.mark.parametrize("recipe_layer_count", [1, 3])
def test_material_reader_rejects_mismatched_layer_counts(tmp_path, recipe_layer_count):
    path = _write_material_file(tmp_path)
    specification = _report_spec()
    layers = specification["mirrors"][0]["layers"]
    specification["mirrors"][0]["layers"] = (layers + layers)[:recipe_layer_count]

    with pytest.raises(
        ValueError,
        match=f"has 2 layers in the coating file and {recipe_layer_count} in the saved recipe",
    ):
        read_coating_materials(path, specification["mirrors"])


@pytest.mark.parametrize(
    ("old", "replacement", "message"),
    [
        ("0.55 1.46 0", "0.3 1.46 0", "strictly increasing wavelengths"),
        ("0.55 1.46 0", "0.55 nan 0", "samples must be finite"),
        ("MATE A14_SIO2_1460", "MATE MISSING_REFERENCE", "No MATE samples were exported"),
    ],
)
def test_invalid_material_data_is_reported_without_inventing_graphs(
    tmp_path, old, replacement, message
):
    path = _write_material_file(tmp_path)
    path.write_text(path.read_text().replace(old, replacement))
    output = tmp_path / "out"
    write_coating_report(_report_spec(), output)
    page = (output / "reports" / "zemax_coating_report" / "index.html").read_text()
    assert "Material data unavailable" in page
    assert message in page
    assert "Mirror 0 — mirror_0" in page
    assert 'id="coating-material-data"' not in page


def test_material_labels_cannot_inject_html_or_close_the_json_script(tmp_path):
    _write_material_file(tmp_path)
    specification = _report_spec()
    label = "</script><script>alert('film')</script>"
    specification["mirrors"][0]["layers"][0]["material"] = label
    output = tmp_path / "out"
    write_coating_report(specification, output)
    page = (output / "reports" / "zemax_coating_report" / "index.html").read_text()
    assert label not in page
    assert "&lt;/script&gt;" in page
    assert _material_payload(page)["materials"][0]["name"] == label


def test_wavelength_inspector_matches_zemax_linear_interpolation():
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is needed to exercise the browser's interpolation.")
    code = MATERIAL_PLOT_SCRIPT + """
const samples = [[400, 2.3, .02], [550, 2.1, .01], [700, 1.9, 0]];
console.log(JSON.stringify([350, 475, 550, 625, 800].map(
  wavelength => CoatingMaterialPlots.interpolate(samples, wavelength))));
"""
    result = subprocess.run(
        [node, "-e", code], check=True, text=True, capture_output=True, timeout=10
    )
    expected = [
        [400, 2.3, 0.02], [475, 2.2, 0.015], [550, 2.1, 0.01],
        [625, 2.0, 0.005], [700, 1.9, 0],
    ]
    for actual_row, expected_row in zip(json.loads(result.stdout), expected, strict=True):
        assert actual_row == pytest.approx(expected_row)


def test_generated_report_runs_without_atlas_or_third_party_packages(tmp_path):
    _write_material_file(tmp_path)
    _write_generated_scripts(tmp_path)
    (tmp_path / "report_spec.json").write_text(json.dumps(_report_spec()))
    script = """
import builtins
import json
import sys
from pathlib import Path

# Match the Python 3.8 zip API used by the Windows OpticStudio host.
original_zip = builtins.zip
def python38_zip(*iterables):
    return original_zip(*iterables)
builtins.zip = python38_zip

sys.path.insert(0, str(Path.cwd() / "scripts" / "reporting"))
from zemax_coating_report import write_coating_report
write_coating_report(json.loads(Path("report_spec.json").read_text()), Path("out"))
"""
    subprocess.run(
        [sys.executable, "-S", "-c", script],
        cwd=tmp_path, check=True, text=True, capture_output=True, timeout=20,
    )
    report_directory = tmp_path / "out" / "reports" / "zemax_coating_report"
    page = (report_directory / "index.html").read_text()
    assert len(_material_payload(page)["materials"]) == 2
    assert len(list(report_directory.glob("*.csv"))) == 2
