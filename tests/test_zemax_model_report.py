"""Tests for the portable prescription-based Zemax model description."""

import json
import math

import pytest

from apollo14.export.zemax.reporting.html_plotting import REPORT_LAYOUT_VERSION
from apollo14.export.zemax.reporting.mirror_geometry import (
    MirrorGeometryReportSpec,
    calculate_mirror_geometry,
)
from apollo14.export.zemax.reporting.position_space_analysis import (
    write_position_space_index,
)
from apollo14.export.zemax.reporting.zemax_model_report import (
    build_model_description,
    write_model_description_report,
)


def _prescription():
    return {
        "units": {"lens": "mm", "wavelength": "um"},
        "system": {
            "mode": "non_sequential",
            "wavelengths_um": [0.46, 0.63],
            "ray_splitting": True,
        },
        "objects": [
            {
                "index": 1,
                "type": "polygon",
                "comment": "chassis",
                "position": [10.0, 20.0, 30.0],
                "tilt_deg": [90.0, 0.0, 0.0],
                "material": "TESTGLASS",
                "inside_of": 0,
                "data": {"polygon_file": "chassis.POB"},
                "face_coatings": {"1": "I.995"},
            },
            {
                "index": 2,
                "type": "rectangular_volume",
                "comment": "aperture outer (A)",
                "position": [0.0, 0.0, 0.0],
                "tilt_deg": [0.0, 0.0, 0.0],
                "material": "",
                "inside_of": 0,
                "ignore_rays": True,
                "do_not_draw": True,
                "data": {
                    "x1_half_width": 4.0,
                    "y1_half_width": 3.0,
                    "x2_half_width": 4.0,
                    "y2_half_width": 3.0,
                    "z_length": 0.001,
                },
            },
            {
                "index": 3,
                "type": "rectangular_volume",
                "comment": "aperture inner (B)",
                "position": [0.0, 0.0, 0.0],
                "tilt_deg": [0.0, 0.0, 0.0],
                "material": "",
                "inside_of": 0,
                "ignore_rays": True,
                "do_not_draw": True,
                "data": {
                    "x1_half_width": 2.0,
                    "y1_half_width": 1.0,
                    "x2_half_width": 2.0,
                    "y2_half_width": 1.0,
                    "z_length": 0.001,
                },
            },
            {
                "index": 4,
                "type": "boolean_native",
                "comment": "A-B",
                "label": "aperture",
                "position": [1.0, 2.0, 3.0],
                "tilt_deg": [0.0, 0.0, 0.0],
                "material": "ABSORB",
                "inside_of": 0,
                "data": {"object_a": 2, "object_b": 3},
            },
            {
                "index": 5,
                "type": "detector_rectangle",
                "comment": "eyebox",
                "position": [0.0, 0.0, 5.0],
                "tilt_deg": [0.0, 0.0, 0.0],
                "material": "",
                "inside_of": 0,
                "data": {
                    "half_width_x": 4.0,
                    "half_width_y": 3.0,
                    "pixels_x": 200,
                    "pixels_y": 180,
                },
                "zemax_local_axes_world": {
                    "x": [1.0, 0.0, 0.0],
                    "y": [0.0, 1.0, 0.0],
                },
            },
            {
                "index": 6,
                "type": "source_two_angle",
                "comment": "field source",
                "label": "fov_p0_p0",
                "position": [0.0, 8.0, 0.0],
                "tilt_deg": [90.0, 0.0, 0.0],
                "material": "",
                "inside_of": 0,
                "data": {
                    "half_width_x": 5.0,
                    "half_width_y": 1.0,
                    "half_angle_x": 0.0,
                    "half_angle_y": 0.0,
                    "layout_rays": 8,
                    "analysis_rays": 20000,
                    "power": 1.0,
                    "sweep_power": 1.0,
                },
                "intended_direction": [0.0, -1.0, 0.0],
                "fov_angles_deg": [0.0, 0.0],
            },
        ],
        "analyses": {"pupil_reports": []},
        "meta": {"notes": "geometry fixture"},
    }


def _write_polygon(path):
    path.write_text(
        "\n".join(
            [
                "! test polygon",
                "! Units: millimetres, object-local coordinates.",
                "V 1 0 0 0",
                "V 2 1 0 0",
                "V 3 0 1 0",
                "T 1 2 3 0 1",
                "",
            ]
        )
    )


def _mirror_geometry_spec():
    return MirrorGeometryReportSpec(
        source="test.design_constants",
        mirror_count=4,
        mirror_width_mm=10.0,
        mirror_plane_to_chassis_deg=30.0,
        wafer_thickness_mm=0.9,
        wafer_angle_deg=30.0,
        mirror_center_pitch_mm=1.8,
        mirror_tip_plane_separation_mm=1.4,
    )


def _write_chassis_polygon(path, shear_y=-1.0):
    # An offset 16 × 24 × 3 mm block: overall Y extent differs from face length.
    vertices = [
        [-3.0, 2.0, -4.0], [13.0, 2.0, -4.0],
        [13.0, 26.0, -4.0], [-3.0, 26.0, -4.0],
        [-3.0, 2.0 + shear_y, -1.0], [13.0, 2.0 + shear_y, -1.0],
        [13.0, 26.0 + shear_y, -1.0], [-3.0, 26.0 + shear_y, -1.0],
    ]
    lines = [
        f"V {number} {x} {y} {z}"
        for number, (x, y, z) in enumerate(vertices, start=1)
    ]
    lines.extend([
        "R 1 2 3 4 0 1", "R 5 8 7 6 0 2",
        "R 1 4 8 5 0 3", "R 2 6 7 3 0 4",
        "R 1 5 6 2 0 5", "R 4 3 7 8 0 6",
    ])
    path.write_text("\n".join(lines) + "\n")


def test_model_report_writes_drawings_complete_tables_and_index_link(tmp_path):
    _write_polygon(tmp_path / "chassis.POB")
    output = tmp_path / "out"

    index_record = write_model_description_report(
        _prescription(), output, model_directory=tmp_path
    )

    assert index_record == {
        "report_name": "zemax_model_description",
        "title": "Zemax model description",
        "html": "reports/zemax_model_description/index.html",
        "json": "reports/zemax_model_description/report.json",
        "detail": "6 objects · 2D/3D geometry and numeric input tables",
    }
    report_directory = output / "reports" / "zemax_model_description"
    report = json.loads((report_directory / "report.json").read_text())
    assert report["prescription"] == _prescription()
    assert report["summary"] == {
        "object_count": 6,
        "drawable_object_count": 4,
        "category_counts": {
            "chassis": 1,
            "helpers": 2,
            "apertures": 1,
            "detectors": 1,
            "sources": 1,
        },
    }
    assert report["warnings"] == []
    assert report["polygon_geometry"]["chassis.POB"]["vertices_local_mm"][2] == [
        0.0,
        1.0,
        0.0,
    ]
    chassis = next(item for item in report["scene"]["objects"] if item["index"] == 1)
    assert chassis["points"][2] == pytest.approx([10.0, 20.0, 31.0])
    assert chassis["material"] == "TESTGLASS"
    for item in report["scene"]["objects"]:
        original = next(obj for obj in _prescription()["objects"] if obj["index"] == item["index"])
        assert item["material"] == original["material"]

    page = (report_directory / "index.html").read_text()
    assert f'data-apollo14-report-layout="{REPORT_LAYOUT_VERSION}"' in page
    assert "2D drawing" in page
    assert "3D drawing" in page
    drawings = page.split('id="model-drawings"', 1)[1].split("</article>")
    for drawing in drawings[:2]:
        assert 'class="plot-materials"' in drawing
        assert "TESTGLASS" in drawing
        assert "ABSORB" in drawing
        assert "Not assigned" in drawing
    assert "Numeric model data" in page
    assert "Identity and hierarchy" in page
    assert "Coordinate units" in page
    assert "Geometry" in page
    assert "Frames and directions" in page
    assert "Polygon file vertices" in page
    assert "Object 5 · eyebox" in page
    assert "System configuration" not in page
    assert "Export metadata" not in page
    assert "Analysis configuration" not in page
    assert "Optical and export properties" not in page
    assert "coating" not in page.casefold()
    assert "I.995" not in page
    assert "analysis_rays" not in page
    assert "source_two_angle" not in page
    assert "Reflective code" not in page
    assert 'id="show-dimensions"' in page
    assert 'id="reset-2d-view"' in page
    assert "coordinatesAtScreen" in page
    assert 'canvas2d.addEventListener("wheel"' in page
    assert "drawDimensionLabels2d" in page
    assert 'id="view3d-drag-mode"' in page
    assert 'state3d.dragMode==="pan"' in page
    assert "state3d.panX+=dx" in page
    assert "20.164690" not in page
    assert 'href="../../../prescription.json"' in page
    assert 'href="../../../chassis.POB"' in page
    assert 'id="tab-mirror-geometry"' not in page

    write_position_space_index(output, [], derived_reports=[index_record])
    index_page = (output / "position_space_index.html").read_text()
    assert (
        'href="reports/zemax_model_description/index.html" target="report-frame"'
        in index_page
    )
    assert "2D/3D geometry and numeric input tables" in index_page


def test_model_report_exposes_missing_polygon_geometry_instead_of_inventing_it(tmp_path):
    report = build_model_description(_prescription(), model_directory=tmp_path)

    assert report["warnings"]
    assert "Could not load polygon geometry" in report["warnings"][0]
    assert report["polygon_geometry"]["chassis.POB"]["vertices_local_mm"] == []
    assert all(item["index"] != 1 for item in report["scene"]["objects"])
    assert report["summary"]["drawable_object_count"] == 3
    assert report["chassis_geometry"] == []


def test_mirror_geometry_tab_uses_one_validated_source_for_svg_tables_and_json(
    tmp_path,
):
    _write_polygon(tmp_path / "chassis.POB")
    prescription = _prescription()
    prescription["analyses"]["mirror_geometry"] = _mirror_geometry_spec().as_dict()

    output = tmp_path / "out"
    index_record = write_model_description_report(
        prescription, output, model_directory=tmp_path
    )
    assert index_record["detail"] == (
        "6 objects · 2D/3D geometry, dimensioned mirror stack, "
        "and numeric input tables"
    )

    report_directory = output / "reports" / "zemax_model_description"
    report = json.loads((report_directory / "report.json").read_text())
    geometry = report["mirror_geometry"]
    assert geometry["source"] == "test.design_constants"
    assert geometry["mirror_height_mm"] == pytest.approx(2.8)
    assert geometry["stack_center_span_mm"] == pytest.approx(5.4)
    assert geometry["mirror_normal_spacing_mm"] == pytest.approx(0.9)
    assert geometry["pitch_from_wafer_mm"] == pytest.approx(1.8)
    assert len(geometry["drawing"]["centers_uv_mm"]) == 4

    page = (report_directory / "index.html").read_text()
    assert 'id="tab-mirror-geometry"' in page
    assert 'aria-controls="mirror-geometry"' in page
    assert "Dimensioned 2D mirror geometry" in page
    assert "A · Full mirror stack" in page
    assert "B · Adjacent mirrors" in page
    assert "C · Spacing and endpoint angle" in page
    assert "D · Chassis-relative angles" in page
    assert "E · One mirror face" in page
    assert "test.design_constants" in page
    assert "1.400000 mm" in page
    assert "0.900000 mm" in page
    assert "physical mirror plane" in page
    assert "dimension or vector" in page
    assert "datum or construction" in page
    assert 'class="mg-physical thick"' in page
    assert 'class="mg-dimension"' in page
    assert "activateTab" in page


def test_mirror_geometry_rejects_incomplete_or_nonphysical_inputs():
    with pytest.raises(ValueError, match="missing required field"):
        calculate_mirror_geometry({"source": "incomplete"})

    invalid = _mirror_geometry_spec().as_dict()
    invalid["mirror_tip_plane_separation_mm"] = 0.0
    with pytest.raises(ValueError, match="must be positive"):
        calculate_mirror_geometry(invalid)


@pytest.mark.parametrize("shear_y, tilt_x", [(-1.0, -12.0), (0.0, 0.0), (1.0, 8.0)])
def test_chassis_dimensions_use_local_faces_and_prescription_tilt(tmp_path, shear_y, tilt_x):
    _write_chassis_polygon(tmp_path / "chassis.POB", shear_y)
    prescription = _prescription()
    prescription["objects"][0]["tilt_deg"] = [tilt_x, 0.0, 0.0]
    report = build_model_description(prescription, tmp_path)

    assert report["warnings"] == []
    geometry, = report["chassis_geometry"]
    assert geometry["width_mm"] == pytest.approx(16.0)
    assert geometry["length_mm"] == pytest.approx(24.0)
    assert geometry["thickness_mm"] == pytest.approx(3.0)
    assert geometry["shear_y_mm"] == pytest.approx(shear_y)
    assert geometry["local_y_extent_mm"] == pytest.approx(24.0 + abs(shear_y))
    assert geometry["end_face_edge_mm"] == pytest.approx(math.sqrt(9.0 + shear_y ** 2))
    assert geometry["prism_angle_deg"] == pytest.approx(math.degrees(math.atan(-shear_y / 3.0)))
    assert geometry["end_face_to_chassis_deg"] == pytest.approx(90.0 - abs(geometry["prism_angle_deg"]))
    assert geometry["pantoscopic_tilt_deg"] == pytest.approx(-tilt_x)
    assert geometry["tilt_x_deg"] == tilt_x
    assert geometry["drawing"]["cross_section_zy_mm"] == [
        [-4.0, 2.0], [-4.0, 26.0], [-1.0, 26.0 + shear_y], [-1.0, 2.0 + shear_y],
    ]
    assert report["prescription"] == prescription


@pytest.mark.parametrize("include_mirrors", [True, False])
def test_chassis_drawings_and_tables_are_in_the_dimensioned_geometry_tab(tmp_path, include_mirrors):
    _write_chassis_polygon(tmp_path / "chassis.POB")
    prescription = _prescription()
    prescription["objects"][0]["tilt_deg"] = [-12.0, 0.0, 0.0]
    if include_mirrors:
        prescription["analyses"]["mirror_geometry"] = _mirror_geometry_spec().as_dict()
    output = tmp_path / "out"
    record = write_model_description_report(prescription, output, tmp_path)
    page = (output / record["html"]).read_text()
    report = json.loads((output / record["json"]).read_text())

    assert "dimensioned chassis" in record["detail"]
    assert 'id="tab-mirror-geometry"' in page
    assert "Dimensioned 2D chassis geometry" in page
    assert ("Mirror and chassis geometry" in page) == include_mirrors
    assert "F · Chassis main face" in page
    assert "G · Chassis cross-section" in page
    assert "H · Pantoscopic tilt" in page
    assert "Chassis linear dimensions" in page
    assert "Chassis angular dimensions" in page
    assert "Prism angle" in page
    assert "12.000°" in page
    assert "-12.000°" in page
    for key in ("width_mm", "length_mm", "thickness_mm"):
        assert f'{report["chassis_geometry"][0][key]:.6f} mm' in page


def test_chassis_recognition_tolerates_rounded_export_vertices_but_rejects_other_shapes(tmp_path):
    polygon = tmp_path / "chassis.POB"
    _write_chassis_polygon(polygon)
    original = polygon.read_text()
    polygon.write_text(original.replace("V 7 13.0 25.0 -1.0", "V 7 13.0 25.00005 -0.99999"))
    report = build_model_description(_prescription(), tmp_path)
    geometry, = report["chassis_geometry"]
    assert geometry["thickness_mm"] == pytest.approx(3.0, abs=1.0e-4)
    assert geometry["shear_y_mm"] == pytest.approx(-1.0, abs=1.0e-4)

    polygon.write_text(original.replace("V 7 13.0 25.0 -1.0", "V 7 13.0 23.0 -1.0"))
    assert build_model_description(_prescription(), tmp_path)["chassis_geometry"] == []


def test_chassis_does_not_report_general_euler_rotation_as_pantoscopic_tilt(tmp_path):
    _write_chassis_polygon(tmp_path / "chassis.POB")
    prescription = _prescription()
    prescription["objects"][0]["tilt_deg"] = [-7.0, 10.0, 0.0]
    report = build_model_description(prescription, tmp_path)

    assert report["chassis_geometry"] == []
    assert "rotation about world X only" in report["warnings"][0]
