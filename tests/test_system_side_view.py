"""Geometry and rendering checks for the dimensioned system side view."""

import copy
import json
import math
import re
import xml.etree.ElementTree as ET
from itertools import pairwise

import pytest

from apollo14.export.zemax.reporting.system_side_view_template import (
    _render_normal_layers,
    _render_tip_box,
)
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


@pytest.mark.parametrize("p,beta", [(7.0, 10.0), (-9.0, 10.0), (0.0, -10.0), (7.0, 0.0)])
def test_mirror_tip_box_uses_chassis_axes_and_internal_end_datums(tmp_path, p, beta):
    view = build_model_description(_system(tmp_path, p, beta), tmp_path)["system_side_view"]
    box = view["mirror_tip_box"]
    half_s = 1.5 * math.cos(math.radians(30.0))
    shear = -3.0 * math.tan(math.radians(beta))
    assert box["bounds_mm"] == pytest.approx(
        {
            "n_min": -0.75,
            "n_max": 0.75,
            "s_min": 1.0 - half_s,
            "s_max": 3.0 + half_s,
            "x_min": -8.0,
            "x_max": 8.0,
        }
    )
    assert box["normal_span_mm"] == pytest.approx(1.5)
    assert box["length_mm"] == pytest.approx(2.0 + 2.0 * half_s)
    assert box["width_x_mm"] == pytest.approx(16.0)
    assert box["projector_end"] == "upper"
    upper, lower = box["end_datums"]["projector"], box["end_datums"]["far"]
    assert upper["s_mm"] == pytest.approx(10.0 + min(0.0, shear))
    assert lower["s_mm"] == pytest.approx(-10.0 + max(0.0, shear))
    assert box["inner_length_mm"] == pytest.approx(20.0 - abs(shear))
    gaps = box["clearances_mm"]
    assert gaps == pytest.approx(
        {
            "world_layer": 0.75,
            "eye_layer": 0.75,
            "projector_offset": upper["s_mm"] - (3.0 + half_s),
            "far_offset": (1.0 - half_s) - lower["s_mm"],
        }
    )
    assert gaps["world_layer"] + box["normal_span_mm"] + gaps["eye_layer"] == pytest.approx(3.0)
    assert gaps["projector_offset"] + box["length_mm"] + gaps["far_offset"] == pytest.approx(
        box["inner_length_mm"]
    )
    assert [tip["label"] for tip in box["tips"]] == ["M0a", "M0b", "M1a", "M1b"]
    assert box["limiting_tips"]["projector_offset"] == "M0b"
    assert box["limiting_tips"]["far_offset"] == "M1a"
    cosine, sine = math.cos(math.radians(p)), math.sin(math.radians(p))
    for datum in (upper, lower):
        for n, s in datum["segment_ns_mm"]:
            # Every point of these full-thickness transverse lines is inside the slanted ends.
            end_shift = (n + 1.5) / 3.0 * shear
            assert -10.0 + end_shift - 1e-9 <= s <= 10.0 + end_shift + 1e-9
    for (n, s), (z, y) in zip(box["outline_ns_mm"], box["outline_zy_mm"], strict=True):
        assert z == pytest.approx(3.0 + n * cosine - s * sine)
        assert y == pytest.approx(20.0 + s * cosine + n * sine)
    for tip in box["tips"]:
        assert tip["clearances_mm"]["world_layer"] + tip["clearances_mm"][
            "eye_layer"
        ] == pytest.approx(3.0)


def test_tip_bounds_include_middle_mirrors_and_preserve_negative_layers(tmp_path):
    prescription = _system(tmp_path, p=0.0)
    middle = copy.deepcopy(prescription["objects"][1])
    middle.update(index=11, comment="middle mirror", position=[12.0, 22.0, 4.0])
    prescription["objects"].append(middle)
    box = build_model_description(prescription, tmp_path)["system_side_view"]["mirror_tip_box"]
    assert box["bounds_mm"]["n_max"] == pytest.approx(1.75)
    assert box["width_x_mm"] == pytest.approx(21.0)
    assert box["clearances_mm"]["eye_layer"] == pytest.approx(-0.25)
    assert box["limiting_tips"]["eye_layer"] == "M1a"
    assert box["length_mm"] == pytest.approx(2.0 + 3.0 * math.cos(math.radians(30.0)))


def test_tip_offsets_stay_signed_when_a_tip_passes_the_internal_end_reference(tmp_path):
    prescription = _system(tmp_path, p=0.0)
    prescription["objects"][1]["position"][1] = 30.0
    box = build_model_description(prescription, tmp_path)["system_side_view"]["mirror_tip_box"]
    assert box["clearances_mm"]["projector_offset"] == pytest.approx(
        -3.0 * math.tan(math.radians(10.0)) - 1.5 * math.cos(math.radians(30.0))
    )


def test_layer_and_end_names_follow_the_actual_pupil_and_projector_sides(tmp_path):
    prescription = _system(tmp_path, p=0.0)
    prescription["objects"][3]["position"][2] = -10.0
    prescription["objects"][4]["position"][1] = 7.0
    prescription["objects"][4]["intended_direction"] = [0.0, 1.0, 0.0]
    for item in prescription["objects"][1:3]:
        item["position"][2] += 0.25
    box = build_model_description(prescription, tmp_path)["system_side_view"]["mirror_tip_box"]
    assert box["face_n_mm"] == {"world": 1.5, "eye": -1.5}
    assert box["clearances_mm"]["eye_layer"] == pytest.approx(1.0)
    assert box["clearances_mm"]["world_layer"] == pytest.approx(0.5)
    assert box["projector_end"] == "lower"
    assert box["end_datums"]["projector"]["s_mm"] == pytest.approx(-10.0)
    assert box["limiting_tips"]["projector_offset"] == "M1a"
    assert box["limiting_tips"]["far_offset"] == "M0b"


def test_no_internal_end_reference_is_invented_for_excessive_shear(tmp_path):
    prescription = _system(tmp_path, beta=85.0)
    record = write_model_description_report(prescription, tmp_path / "out", tmp_path)
    report = json.loads((tmp_path / "out" / record["json"]).read_text())
    box = report["system_side_view"]["mirror_tip_box"]
    assert box["end_datums"] == {}
    assert box["inner_length_mm"] is None
    assert box["clearances_mm"]["far_offset"] is None
    assert box["clearances_mm"]["projector_offset"] is None
    assert (
        "no full-thickness rectangle inside the chassis"
        in (tmp_path / "out" / record["html"]).read_text()
    )


def test_short_chassis_keeps_length_label_inside_svg(tmp_path):
    prescription = _system(tmp_path, p=0.0)
    lines = []
    for line in (tmp_path / "chassis.POB").read_text().splitlines():
        fields = line.split()
        if fields[0] == "V":
            fields[3] = str(float(fields[3]) / 4.0)
        lines.append(" ".join(fields))
    (tmp_path / "chassis.POB").write_text("\n".join(lines) + "\n")
    for item, s in zip(prescription["objects"][1:3], (0.8, -0.8), strict=True):
        item["position"][1] = 20.0 + s
    view = build_model_description(prescription, tmp_path)["system_side_view"]
    svg = ET.fromstring(_render_tip_box(view))
    length = next(text for text in svg.iter("text") if text[0].text == "L")
    assert length[1].text == "5.000 mm"
    assert 0.0 <= float(length.attrib["x"]) < float(svg.attrib["viewBox"].split()[2]) - 100.0


@pytest.mark.parametrize(
    "normal_offset,alpha", [(2.0, 30.0), (-2.0, 30.0), (0.75, 30.0), (0.0, 0.0)]
)
def test_negative_or_zero_layer_spans_keep_labels_in_separate_rows(tmp_path, normal_offset, alpha):
    prescription = _system(tmp_path, p=0.0)
    for item in prescription["objects"][1:3]:
        item["position"][2] += normal_offset
        item["tilt_deg"][0] = -alpha
    view = build_model_description(prescription, tmp_path)["system_side_view"]
    svg = ET.fromstring(_render_normal_layers(view))
    labels = [
        text
        for text in svg.iter("text")
        if any(symbol in text[0].text for symbol in ("tW", "B_n", "tE"))
    ]
    assert len(labels) == 3
    rows = sorted(float(label.attrib["y"]) for label in labels)
    assert all(second - first >= 45.0 for first, second in pairwise(rows))
    for label in labels:
        assert 0.0 < float(label.attrib["x"]) < float(svg.attrib["viewBox"].split()[2])
        assert 0.0 < float(label.attrib["y"]) < float(svg.attrib["viewBox"].split()[3]) - 20.0


@pytest.mark.parametrize("p,eye_sign", [(7.0, 1.0), (-9.0, 1.0), (0.0, -1.0)])
def test_normal_section_preserves_mirror_angle_and_labels_dimension_reference_planes(
    tmp_path, p, eye_sign
):
    prescription = _system(tmp_path, p=p)
    prescription["objects"][3]["position"][2] = 3.0 + eye_sign * 20.0
    view = build_model_description(prescription, tmp_path)["system_side_view"]
    svg = ET.fromstring(_render_normal_layers(view))
    mirror = svg.find("line[@class='mg-physical thick']")
    delta_x = float(mirror.attrib["x2"]) - float(mirror.attrib["x1"])
    delta_y = float(mirror.attrib["y2"]) - float(mirror.attrib["y1"])
    assert math.degrees(math.atan2(-delta_x, -delta_y)) == pytest.approx(30.0, abs=1e-3)
    planes = {
        symbol: svg.find(f"line[@id='mirror-normal-layers-{symbol}']")
        for symbol in ("C_W", "B_W", "B_E", "C_E")
    }
    plane_x = {symbol: float(line.attrib["x1"]) for symbol, line in planes.items()}
    ordered = [plane_x[symbol] for symbol in ("C_W", "B_W", "B_E", "C_E")]
    assert ordered == sorted(ordered, reverse=eye_sign < 0.0)
    for axis in ("x1", "x2"):
        assert (
            min(plane_x["B_W"], plane_x["B_E"])
            <= float(mirror.attrib[axis])
            <= max(plane_x["B_W"], plane_x["B_E"])
        )
    for symbol, pair in (("tW", ("C_W", "B_W")), ("B_n", ("B_W", "B_E")), ("tE", ("B_E", "C_E"))):
        label = next(text for text in svg.iter("text") if text[0].text == symbol)
        assert all(plane in label[2].text for plane in pair)
        y = float(label.attrib["y"]) - 28.0
        assert any(
            sorted((float(line.attrib["x1"]), float(line.attrib["x2"])))
            == pytest.approx(sorted(plane_x[plane] for plane in pair))
            and float(line.attrib["y1"]) == pytest.approx(y)
            and float(line.attrib["y2"]) == pytest.approx(y)
            for line in svg.findall("line[@class='mg-dimension']")
        )


def test_side_view_html_tables_svg_and_json_share_the_saved_geometry(tmp_path):
    prescription = _system(tmp_path)
    prescription["objects"][1]["comment"] = "mirror_<script>alert(1)</script>"
    prescription["objects"][0].update(material="CHASSIS_GLASS", face_coatings={"1": "I.995"})
    prescription["objects"][1].update(material="GLASS_<special>", face_coatings={"1": "STACK_<M0>"})
    prescription["objects"][2].update(material="OTHER_GLASS", face_coatings={"1": "STACK_M1"})
    prescription["objects"][-1]["material"] = "ABSORB"
    record = write_model_description_report(prescription, tmp_path / "out", tmp_path)
    page = (tmp_path / "out" / record["html"]).read_text()
    report = json.loads((tmp_path / "out" / record["json"]).read_text())
    view = report["system_side_view"]
    assert view["chassis"]["material"] == "CHASSIS_GLASS"
    assert view["chassis"]["face_coatings"] == {"1": "I.995"}
    for mirror, original in zip(view["mirrors"], prescription["objects"][1:3], strict=True):
        assert mirror["material"] == original["material"]
        assert mirror["face_coatings"] == original["face_coatings"]
    assert view["aperture"]["material"] == "ABSORB"
    assert view["projector"]["material"] == view["pupil"]["material"] == ""
    side_panel = page.split('id="system-side-view"', 1)[1].split("</section>", 1)[0]
    assert 'class="plot-materials"' in side_panel
    assert "CHASSIS_GLASS" in side_panel
    assert "GLASS_&lt;special&gt;" in side_panel
    assert "OTHER_GLASS" in side_panel
    assert "STACK_&lt;M0&gt; (face 1)" in side_panel
    assert "STACK_M1 (face 1)" in side_panel
    assert "Not assigned" in side_panel
    assert "GLASS_<special>" not in page
    assert "STACK_<M0>" not in page
    assert report["system_side_view"]["projector"]["axis_tilt_deg"] == pytest.approx(11.0)
    assert 'id="tab-system-side-view"' in page
    assert "I · Entire system, world Y–Z" in page
    assert "J · Angles in terms of p" in page
    assert "L · All chassis face and corner angles" in page
    assert "M · Mirror-tip boundary rectangle and chassis clearances" in page
    assert "Chassis sizes relative to the mirror-tip box" in page
    assert "Distances from every mirror tip" in page
    assert "t = tW + B_n + tE" in page
    assert "L_in = dP + B_s + dF" in page
    assert 'class="mg-tip-boundary"' in page
    assert 'class="mg-projector-datum"' in page
    assert 'class="mg-far-datum"' in page
    box = report["system_side_view"]["mirror_tip_box"]
    for value in box["clearances_mm"].values():
        assert f"{value:.3f}" in page
    for tip in box["tips"]:
        assert f"<td>{tip['label']}</td>" in page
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
    assert len(drawings) == 10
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


@pytest.mark.parametrize(
    "object_index,field,value",
    [
        (2, "x1_half_width", "nan"),
        (2, "y1_half_width", "inf"),
        (2, "x2_half_width", "nan"),
        (2, "y2_half_width", "-inf"),
        (5, "half_width_x", "1e400"),
        (4, "half_width_y", True),
        (8, "y1_half_width", "nan"),
        (9, "x1_half_width", "-inf"),
    ],
)
def test_malformed_sizes_warn_without_preventing_report_generation(
    tmp_path, object_index, field, value
):
    prescription = _system(tmp_path)
    item = next(item for item in prescription["objects"] if item["index"] == object_index)
    item["data"][field] = value
    output = tmp_path / "out"
    record = write_model_description_report(prescription, output, tmp_path)
    report = json.loads((output / record["json"]).read_text())
    page = (output / record["html"]).read_text()
    assert report["system_side_view"] is None
    warning = next(warning for warning in report["warnings"] if "positive finite number" in warning)
    assert "Dimensioned system side view was omitted" in warning
    if object_index == 2:
        assert field in warning
    assert warning in page
    assert report["scene"]["objects"]
    assert 'id="tab-system-side-view"' not in page
    assert any(item["index"] == 3 for item in report["scene"]["objects"])
