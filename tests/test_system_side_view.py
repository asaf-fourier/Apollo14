"""Geometry and rendering checks for the dimensioned system side view."""

import copy
import json
import math
import re
import xml.etree.ElementTree as ET

import pytest

from apollo14.export.zemax.reporting.zemax_model_report import (
    build_model_description,
    write_model_description_report,
)


def _system(tmp_path, p=7.0, beta=10.0):
    cosine, sine = math.cos(math.radians(p)), math.sin(math.radians(p))
    shear = -3.0 * math.tan(math.radians(beta))
    vertices = [
        [x, y + offset, z]
        for z, offset in ((-1.5, 0.0), (1.5, shear))
        for x in (-8.0, 8.0)
        for y in (-10.0, 10.0)
    ]
    lines = [f"V {index} {x} {y} {z}" for index, (x, y, z) in enumerate(vertices, 1)]
    lines.extend(
        [
            "R 1 2 4 3 0 1",
            "R 5 7 8 6 0 2",
            "R 1 5 6 2 0 3",
            "R 3 4 8 7 0 4",
            "R 1 3 7 5 0 5",
            "R 2 6 8 4 0 6",
        ]
    )
    (tmp_path / "chassis.POB").write_text("\n".join(lines) + "\n")

    def position(s, n=0.0):
        return [7.0, 20.0 + s * cosine + n * sine, 3.0 - s * sine + n * cosine]

    objects = [
        {
            "index": 1,
            "type": "polygon",
            "comment": "chassis",
            "position": [7.0, 20.0, 3.0],
            "tilt_deg": [-p, 0.0, 0.0],
            "data": {"polygon_file": "chassis.POB"},
        }
    ]
    for index, s in enumerate((3.0, 1.0), 2):
        objects.append(
            {
                "index": index,
                "type": "rectangular_volume",
                "comment": f"mirror_{index - 2}",
                "position": position(s),
                "tilt_deg": [-p - 30.0, 0.0, 0.0],
                "inside_of": 1,
                "data": {"x1_half_width": 8.0, "y1_half_width": 1.5, "z_length": 0.001},
            }
        )
    q = p + 4.0
    objects.extend(
        [
            {
                "index": 4,
                "type": "detector_rectangle",
                "comment": "pupil",
                "position": [7.0, 17.0, 23.0],
                "tilt_deg": [-180.0, 0.0, 0.0],
                "data": {"half_width_x": 7.0, "half_width_y": 9.0},
            },
            {
                "index": 5,
                "type": "source_two_angle",
                "label": "fov_p0_p0",
                "position": position(13.0),
                "tilt_deg": [90.0 - q, 0.0, 0.0],
                "data": {"half_width_x": 6.0, "half_width_y": 1.0},
                "intended_direction": [0.0, -math.cos(math.radians(q)), math.sin(math.radians(q))],
                "fov_angles_deg": [0.0, 0.0],
            },
        ]
    )
    off_axis = copy.deepcopy(objects[-1])
    off_axis.update(index=6, label="off_axis_field", fov_angles_deg=[10.0, 10.0])
    off_axis["tilt_deg"][1] = 10.0
    objects.append(off_axis)
    ambient = copy.deepcopy(objects[3])
    ambient.update(index=7, comment="ambient_z_pos")
    objects.append(ambient)
    for index, name, half_width, half_height in ((8, "outer", 7.0, 3.0), (9, "inner", 6.0, 1.5)):
        objects.append(
            {
                "index": index,
                "type": "rectangular_volume",
                "comment": name,
                "position": [0.0, 0.0, 0.0],
                "tilt_deg": [0.0, 0.0, 0.0],
                "do_not_draw": True,
                "ignore_rays": True,
                "data": {
                    "x1_half_width": half_width,
                    "y1_half_width": half_height,
                    "z_length": 0.001,
                },
            }
        )
    objects.append(
        {
            "index": 10,
            "type": "boolean_native",
            "label": "aperture",
            "position": position(11.0),
            "tilt_deg": [100.0 - p, 0.0, 0.0],
            "data": {"object_a": 8, "object_b": 9},
        }
    )
    return {"units": {"lens": "mm"}, "objects": objects}


@pytest.mark.parametrize("p", [0.0, 7.0, -9.0])
def test_side_view_preserves_placements_and_expresses_angles_in_p(tmp_path, p):
    prescription = _system(tmp_path, p)
    report = build_model_description(prescription, tmp_path)
    assert report["warnings"] == []
    view = report["system_side_view"]
    assert view["pantoscopic_tilt_deg"] == pytest.approx(p)
    assert view["projector"]["object_index"] == 5
    assert view["pupil"]["object_index"] == 4
    assert view["projector"]["axis_tilt_deg"] == pytest.approx(p + 4.0)
    assert view["projector"]["axis_to_chassis_deg"] == pytest.approx(4.0)
    assert view["chassis"]["end_face_world_angle_deg"] == pytest.approx(p - 10.0)
    assert view["pupil"]["plane_lean_deg"] == pytest.approx(0.0)
    assert view["pupil"]["plane_to_chassis_deg"] == pytest.approx(-p)
    assert view["aperture"]["clear_height_mm"] == 3.0
    assert view["aperture"]["clear_width_mm"] == 12.0
    assert len(view["mirrors"]) == 2
    for mirror, original in zip(view["mirrors"], prescription["objects"][1:3], strict=True):
        assert mirror["plane_to_chassis_deg"] == pytest.approx(30.0)
        assert mirror["plane_lean_deg"] == pytest.approx(p + 30.0)
        assert mirror["center_zy_mm"] == pytest.approx(original["position"][1:][::-1])
        lower, upper = mirror["segment_zy_mm"]
        assert math.dist(lower, upper) == pytest.approx(3.0)
        assert upper[0] - lower[0] == pytest.approx(-3.0 * math.sin(math.radians(p + 30.0)))
        assert upper[1] - lower[1] == pytest.approx(3.0 * math.cos(math.radians(p + 30.0)))
    (pitch,) = view["mirror_pitches"]
    assert pitch["pitch_mm"] == pytest.approx(2.0)
    assert pitch["normal_offset_mm"] == pytest.approx(0.0, abs=1e-12)
    assert pitch["delta_y_mm"] == pytest.approx(-2.0 * math.cos(math.radians(p)))
    assert pitch["delta_z_mm"] == pytest.approx(2.0 * math.sin(math.radians(p)))
    face_z = 3.0 + 1.5 / math.cos(math.radians(p)) + 3.0 * math.tan(math.radians(p))
    assert view["pupil_gap"]["distance_mm"] == pytest.approx(23.0 - face_z)
    assert report["prescription"] == prescription


def test_incident_axis_stops_at_glass_entry(tmp_path):
    view = build_model_description(_system(tmp_path), tmp_path)["system_side_view"]
    source = view["projector"]
    z, y = source["entry_point_zy_mm"]
    cosine, sine = math.cos(math.radians(7.0)), math.sin(math.radians(7.0))
    local_y = (y - 20.0) * cosine - (z - 3.0) * sine
    local_z = (y - 20.0) * sine + (z - 3.0) * cosine
    assert -1.5 <= local_z <= 1.5
    assert local_y == pytest.approx(10.0 - (local_z + 1.5) * math.tan(math.radians(10.0)))
    dz, dy = z - source["center_zy_mm"][0], y - source["center_zy_mm"][1]
    assert source["entry_distance_mm"] == pytest.approx(math.hypot(dz, dy))
    assert dz * source["direction_zy"][1] - dy * source["direction_zy"][0] == pytest.approx(0.0)


@pytest.mark.parametrize("p,beta", [(7.0, 10.0), (-9.0, 10.0), (0.0, -10.0), (7.0, 0.0)])
def test_chassis_interior_angles_follow_vertices_and_are_independent_of_p(tmp_path, p, beta):
    view = build_model_description(_system(tmp_path, p, beta), tmp_path)["system_side_view"]
    corners = view["chassis"]["corner_angles_deg"]
    assert corners == pytest.approx(
        {"A": 90.0 + beta, "B": 90.0 - beta, "C": 90.0 + beta, "D": 90.0 - beta}
    )
    assert sum(corners.values()) == pytest.approx(360.0)


def test_side_view_html_tables_svg_and_json_share_the_saved_geometry(tmp_path):
    prescription = _system(tmp_path)
    prescription["objects"][1]["comment"] = "mirror_<script>alert(1)</script>"
    record = write_model_description_report(prescription, tmp_path / "out", tmp_path)
    page = (tmp_path / "out" / record["html"]).read_text()
    report = json.loads((tmp_path / "out" / record["json"]).read_text())
    assert report["system_side_view"]["projector"]["axis_tilt_deg"] == pytest.approx(11.0)
    assert 'id="tab-system-side-view"' in page
    assert "I · Entire system, world Y–Z" in page
    assert "J · Angles in terms of p" in page
    assert "L · All chassis face and corner angles" in page
    for label in (
        "Y · world +Y",
        "S · chassis plane",
        "M · mirror M0 plane",
        "P · projector axis",
        "N · main-face normal",
        "E · end faces BC / AD",
        "γA",
        "γB",
        "γC",
        "γD",
    ):
        assert label in page
    assert "γA = γC = 90° + β = 100.000°" in page
    assert "γB = γD = 90° − β = 80.000°" in page
    assert "K · Mirror dimensions in side view" in page
    assert "All mirror planes" in page
    assert "p + α = 37.000°" in page
    assert "p + δ = 11.000°" in page
    assert "p − β = -3.000°" in page
    assert "ε − p = -7.000°" in page
    assert "Axis to glass:" in page
    assert "κ = -10.000°" in page
    assert "mirror_&lt;script&gt;alert(1)&lt;/script&gt;" in page
    assert "mirror_<script>" not in page
    # SVGs remain valid independent documents, including their dimension arrows.
    drawings = re.findall(r"<svg\b.*?</svg>", page, re.S)
    assert len(drawings) == 8
    for drawing in drawings:
        ET.fromstring(drawing)


def test_side_view_omits_ambiguous_central_source_and_unavailable_pupil_gap(tmp_path):
    prescription = _system(tmp_path)
    prescription["objects"][3]["position"][1] = 100.0
    assert build_model_description(prescription, tmp_path)["system_side_view"]["pupil_gap"] is None
    prescription["objects"][5]["fov_angles_deg"] = [0.0, 0.0]
    assert build_model_description(prescription, tmp_path)["system_side_view"] is None


def test_side_view_rejects_out_of_plane_mirror_rotation(tmp_path):
    prescription = _system(tmp_path)
    prescription["objects"][1]["tilt_deg"][1] = 5.0
    report = build_model_description(prescription, tmp_path)
    assert report["system_side_view"] is None
    assert "rotations about world X only" in report["warnings"][0]


@pytest.mark.parametrize(
    "object_index,field,value",
    [
        (1, "position", [0.0, 0.0]),
        (2, "position", [0.0, 0.0]),
        (4, "position", [0.0, 0.0]),
        (5, "position", [0.0, 0.0]),
        (10, "position", [0.0, 0.0]),
        (5, "intended_direction", []),
        (5, "intended_direction", [0.0, -1.0]),
        (5, "intended_direction", [0.0, -1.0, 0.0, 0.0]),
        (5, "intended_direction", "010"),
        (5, "intended_direction", [0.0, "nan", 1.0]),
        (4, "position", [0.0, "inf", 1.0]),
        (2, "tilt_deg", [0.0, "nan", 0.0]),
        (5, "intended_direction", [0.0, True, 0.0]),
    ],
)
def test_malformed_vectors_warn_without_preventing_report_generation(
    tmp_path, object_index, field, value
):
    prescription = _system(tmp_path)
    item = next(item for item in prescription["objects"] if item["index"] == object_index)
    item[field] = value

    output = tmp_path / "out"
    record = write_model_description_report(prescription, output, tmp_path)
    report = json.loads((output / record["json"]).read_text())
    page = (output / record["html"]).read_text()

    assert report["system_side_view"] is None
    warning = next(
        warning
        for warning in report["warnings"]
        if warning.startswith("Dimensioned system side view was omitted:")
    )
    assert field in warning
    assert "three finite numbers" in warning
    assert warning in page
    assert 'id="tab-system-side-view"' not in page
    assert any(item["index"] == 3 for item in report["scene"]["objects"])
