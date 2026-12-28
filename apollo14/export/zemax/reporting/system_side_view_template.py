"""Dimensioned SVG system side view and its pantoscopic angle relationships."""

import html
import math

if __package__:
    from .mirror_geometry_template import (
        _angle,
        _angle_arc,
        _circle,
        _dimension,
        _extension_lines,
        _figure,
        _fit_transform,
        _line,
        _polyline,
        _short,
        _svg_close,
        _svg_open,
        _text,
    )
else:
    from mirror_geometry_template import (
        _angle,
        _angle_arc,
        _circle,
        _dimension,
        _extension_lines,
        _figure,
        _fit_transform,
        _line,
        _polyline,
        _short,
        _svg_close,
        _svg_open,
        _text,
    )


def material_label(part):
    """Display the saved material without guessing a medium for empty assignments."""
    return str(part.get("material") or "Not assigned")


def coating_label(part):
    groups = {}
    for face, coating in (part.get("face_coatings") or {}).items():
        if coating:
            groups.setdefault(str(coating), []).append(str(face))
    return "; ".join(
        f"{name} ({'face' if len(faces) == 1 else 'faces'} {', '.join(faces)})"
        for name, faces in groups.items()
    )


def render_material_key(parts, include_coatings=False):
    """Keep material names next to a plot, with wrapping for long catalog names."""
    groups = {}
    coatings = []
    for label, part in parts:
        groups.setdefault(material_label(part), []).append(label)
        coating = coating_label(part)
        if include_coatings and coating:
            coatings.append(f"{label}: {coating}")
    entries = "".join(
        "<div><dt>{}</dt><dd>{}</dd></div>".format(
            html.escape(", ".join(labels)), html.escape(material)
        )
        for material, labels in groups.items()
    )
    note = (
        "<p><strong>Surface coatings:</strong> " + html.escape(" · ".join(coatings)) + "</p>"
        if coatings
        else ""
    )
    return (
        '<div class="plot-materials"><strong>Materials</strong><dl>'
        + entries
        + "</dl>"
        + note
        + "</div>"
    )


def render_system_side_view_tab(geometry):
    if geometry is None:
        return "", ""
    p = geometry["pantoscopic_tilt_deg"]
    button = (
        '<button id="tab-system-side-view" class="report-tab" type="button" '
        'role="tab" aria-selected="false" aria-controls="system-side-view" '
        'tabindex="-1">System side view</button>'
    )
    panel = (
        '<section id="system-side-view" class="tab-panel system-side-view" '
        'role="tabpanel" aria-labelledby="tab-system-side-view">'
        "<h2>Full system side view · pantoscopic reference</h2>"
        f"<p><strong>p = {_angle(p)}°</strong> is the pantoscopic tilt. "
        "The world Y–Z drawing shows the saved projector emitting plane, entry "
        "aperture, chassis, every mirror, and pupil. Widths run along X, out of "
        "the page. The purple dashed segment is the incident projector axis "
        "up to the glass entry. Projector dimensions describe its emitting "
        "plane; the export does not contain a projector housing.</p>"
        '<div class="system-side-layout">'
        + _render_system(geometry)
        + '<div class="system-side-details">'
        + _render_angles(geometry)
        + _render_mirrors(geometry)
        + "</div></div>"
        + _render_chassis_angles(geometry)
        + _render_mirror_tip_clearances(geometry)
        + _render_tables(geometry)
        + "</section>"
    )
    return button, panel


def _render_system(geometry):
    width, height = 860.0, 920.0
    prefix = "system-side"
    chassis = geometry["chassis"]
    projector, pupil = geometry["projector"], geometry["pupil"]
    aperture = geometry["aperture"]
    box = geometry["mirror_tip_box"]
    fitting = list(chassis["outline_zy_mm"]) + box["outline_zy_mm"]
    for part in [projector, pupil, *geometry["mirrors"]]:
        fitting.extend(part["segment_zy_mm"])
    if aperture:
        fitting.extend(aperture["segment_zy_mm"])
    transform, _ = _fit_transform(fitting, width, height, 180.0, 150.0)
    parts = [_svg_open(prefix, width, height, "Dimensioned side view of the full optical system")]
    outline = [transform(point) for point in chassis["outline_zy_mm"]]
    parts.append(_polyline([*outline, outline[0]], "chassis-face"))
    boundary = [transform(point) for point in box["outline_zy_mm"]]
    parts.append(_polyline([*boundary, boundary[0]], "tip-boundary"))
    for mirror in geometry["mirrors"]:
        segment = [transform(point) for point in mirror["segment_zy_mm"]]
        parts.append(_line(*segment, "physical thick"))
        center = transform(mirror["center_zy_mm"])
        parts.append(
            _text(
                max(point[0] for point in segment) + 12.0,
                center[1] + 5.0,
                [mirror["label"]],
                "start",
                "mirror-label",
            )
        )

    parts.append(_line(*(transform(point) for point in projector["segment_zy_mm"]), "projector"))
    source_point = transform(projector["center_zy_mm"])
    entry = projector["entry_point_zy_mm"]
    if entry is not None:
        parts.append(_arrow(prefix, source_point, transform(entry), "projector-axis"))
    if aperture:
        outer = [transform(point) for point in aperture["segment_zy_mm"]]
        inner = [transform(point) for point in aperture["clear_segment_zy_mm"]]
        parts.append(_line(outer[0], inner[0], "aperture-frame"))
        parts.append(_line(inner[1], outer[1], "aperture-frame"))
        parts.append(_line(*inner, "aperture-opening"))
        parts.append(
            _callout(
                transform(aperture["center_zy_mm"]),
                (450.0, 42.0),
                [
                    "Entry aperture",
                    f"Clear {_short(aperture['clear_width_mm'])} × {_short(aperture['clear_height_mm'])} mm",
                    f"Outer {_short(aperture['width_mm'])} × {_short(aperture['height_mm'])} mm",
                    "Material: " + material_label(aperture),
                ],
                "aperture-label",
            )
        )
    projector_labels = [
        "Projector emitting plane",
        f"{_short(projector['width_mm'])} × {_short(projector['height_mm'])} mm",
        f"Axis: p + δ = {_angle(projector['axis_tilt_deg'])}°",
    ]
    if projector["entry_distance_mm"] is not None:
        projector_labels.append(f"Axis to glass: {_short(projector['entry_distance_mm'])} mm")
    parts.append(
        _callout(
            source_point,
            (30.0, 42.0),
            projector_labels,
            "projector-label",
        )
    )

    pupil_points = [transform(point) for point in pupil["segment_zy_mm"]]
    parts.append(_line(*pupil_points, "pupil"))
    pupil_center = transform(pupil["center_zy_mm"])
    parts.append(_circle(pupil_center, 3.5, "center-point"))
    parts.append(
        _text(
            pupil_center[0],
            min(point[1] for point in pupil_points) - 40.0,
            [
                "Pupil plane",
                f"Width (X) {_short(pupil['width_mm'])} mm",
            ],
            "middle",
            "pupil-label",
        )
    )
    parts.append(
        _offset_dimension(
            prefix,
            *pupil_points,
            35.0,
            [f"H = {_short(pupil['height_mm'])} mm"],
            (pupil_center[0] + 50.0, pupil_center[1] - 15.0),
        )
    )
    p = geometry["pantoscopic_tilt_deg"]
    p_radians = math.radians(p)
    pupil_datum = (
        pupil_center[0] - 130.0 * math.sin(p_radians),
        pupil_center[1] - 130.0 * math.cos(p_radians),
    )
    parts.append(_line(pupil_center, pupil_datum, "construction"))
    if abs(pupil["plane_to_chassis_deg"]) > 1.0e-9:
        parts.append(
            _angle_arc(
                pupil_center,
                70.0,
                *sorted((90.0 + p, 90.0 + pupil["plane_lean_deg"])),
                "panto-angle",
            )
        )
    parts.append(
        _text(
            pupil_center[0] - 30.0,
            pupil_center[1] - 110.0,
            ["Pupil relative to chassis", f"ε − p = {_angle(pupil['plane_to_chassis_deg'])}°"],
            "end",
            "pupil-label",
        )
    )

    length_points = [transform(point) for point in chassis["length_segment_zy_mm"]]
    parts.append(
        _offset_dimension(
            prefix,
            *length_points,
            -50.0,
            [
                "Chassis length",
                f"L = {_short(chassis['length_mm'])} mm",
                f"Width (X) {_short(chassis['width_mm'])} mm",
                "Material: " + material_label(chassis),
            ],
            (18.0, sum(point[1] for point in length_points) / 2.0),
        )
    )
    thickness = [transform(point) for point in chassis["thickness_segment_zy_mm"]]
    parts.append(
        _offset_dimension(
            prefix,
            *thickness,
            55.0,
            [f"t = {_short(chassis['thickness_mm'])} mm"],
            (thickness[0][0] - 30.0, max(point[1] for point in thickness) + 85.0),
        )
    )

    origin = transform(chassis["origin_zy_mm"])
    parts.append(_circle(origin, 4.0, "center-point"))
    parts.append(_text(origin[0] + 10.0, origin[1] - 9.0, ["C"], "start", "plane-label"))
    datum = length_points[0]
    parts.append(_line(datum, (datum[0], datum[1] - 110.0), "construction"))
    if abs(p) > 1.0e-9:
        parts.append(_angle_arc(datum, 80.0, *sorted((90.0, 90.0 + p)), "panto-angle"))
    parts.append(
        _text(datum[0] - 130.0, datum[1] - 35.0, [f"p = {_angle(p)}°"], "start", "dimension-label")
    )

    mirror = geometry["mirrors"][0]
    parts.append(
        _callout(
            transform(mirror["center_zy_mm"]),
            (420.0, 230.0),
            [
                f"{len(geometry['mirrors'])} mirrors",
                f"First mirror: {_short(mirror['width_mm'])} × {_short(mirror['height_mm'])} mm",
                f"Plane lean: p + α = {_angle(mirror['plane_lean_deg'])}°",
            ],
            "mirror-label",
        )
    )
    gap = geometry["pupil_gap"]
    if gap is not None:
        gap_points = [transform(point) for point in gap["segment_zy_mm"]]
        parts.append(
            _offset_dimension(
                prefix,
                *gap_points,
                75.0,
                ["Z gap at pupil-center Y", f"{_short(gap['distance_mm'])} mm"],
                ((gap_points[0][0] + gap_points[1][0]) / 2.0 - 75.0, gap_points[0][1] + 100.0),
            )
        )

    axis_origin = (55.0, height - 40.0)
    parts.append(_arrow(prefix, axis_origin, (130.0, axis_origin[1]), "axis"))
    parts.append(_arrow(prefix, axis_origin, (55.0, axis_origin[1] - 70.0), "axis"))
    parts.append(_text(140.0, axis_origin[1] + 4.0, ["+Z"], "start", "plane-label"))
    parts.append(_text(45.0, axis_origin[1] - 80.0, ["+Y"], "start", "plane-label"))
    parts.append(
        _text(
            width - 30.0,
            height - 35.0,
            ["C = saved chassis origin · all lengths in mm"],
            "end",
            "plane-label",
        )
    )
    parts.append(_svg_close())
    material_parts = [("Chassis", chassis)] + [
        (mirror["label"], mirror) for mirror in geometry["mirrors"]
    ]
    if aperture:
        material_parts.append(("Aperture", aperture))
    material_parts.extend((("Projector emitting plane", projector), ("Pupil plane", pupil)))
    return _figure(
        "system-overview",
        "I · Entire system, world Y–Z",
        "Equal scale on both axes; the teal rectangle bounds all mirror tips in the chassis frame (dimensions in M)",
        '<div class="system-svg-scroll">'
        + "".join(parts)
        + "</div>"
        + render_material_key(material_parts),
    )


def _render_angles(geometry):
    width, height = 700.0, 540.0
    origin = (260.0, 350.0)
    p = geometry["pantoscopic_tilt_deg"]
    mirror, projector = geometry["mirrors"][0], geometry["projector"]
    parts = [_svg_open("system-angles", width, height, "Angles expressed using pantoscopic tilt p")]
    for lean, length, style, label, text_point in (
        (0.0, 275.0, "construction", "Y · world +Y", (310.0, 60.0)),
        (p, 225.0, "physical chassis", "S · chassis plane", (310.0, 115.0)),
        (mirror["plane_lean_deg"], 230.0, "physical", "M · mirror M0 plane", (20.0, 170.0)),
        (projector["axis_tilt_deg"], 290.0, "projector-axis", "P · projector axis", (20.0, 32.0)),
    ):
        endpoint = _polar_point(origin, length, 90.0 + lean)
        parts.append(_line(origin, endpoint, style))
        parts.append(_label_leader(endpoint, text_point, [label]))
    parts.append(_circle(origin, 3.5, "center-point"))
    for start, end, radius, style, symbol, label in (
        (0.0, p, 70.0, "panto-angle", "p", (305.0, 286.0)),
        (p, projector["axis_tilt_deg"], 125.0, "projector-angle", "δ", (305.0, 229.0)),
        (p, mirror["plane_lean_deg"], 180.0, "mirror-angle", "α", (155.0, 216.0)),
    ):
        parts.append(
            _labelled_angle(origin, radius, 90.0 + start, 90.0 + end, symbol, label, style)
        )
    for y, lines, style in (
        (195.0, [f"p = {_angle(p)}°", "Y → S · pantoscopic tilt"], "dimension-label"),
        (
            265.0,
            [f"α = {_angle(mirror['plane_to_chassis_deg'])}°", "S → M · mirror to chassis"],
            "mirror-label",
        ),
        (
            335.0,
            [f"δ = {_angle(projector['axis_to_chassis_deg'])}°", "S → P · projector to chassis"],
            "projector-label",
        ),
    ):
        parts.append(_text(390.0, y, lines, "start", style))
    parts.append(
        _text(
            30.0,
            410.0,
            [
                f"θM = p + α = {_angle(mirror['plane_lean_deg'])}°   (Y → M)",
                f"θP = p + δ = {_angle(projector['axis_tilt_deg'])}°   (Y → P)",
            ],
            "start",
            "dimension-label",
        )
    )
    parts.append(
        _text(
            30.0,
            475.0,
            [
                "Lines are translated to one origin; their saved angles are preserved.",
                "P points opposite the emitted light to share the upward reference.",
                "Positive angles turn counterclockwise, from +Y toward −Z.",
            ],
            "start",
            "plane-label",
        )
    )
    parts.append(_svg_close())
    return _figure(
        "system-angle-detail",
        "J · Angles in terms of p",
        "Each arc names an angle between two labelled lines; the key gives its value and direction",
        '<div class="system-detail-scroll">'
        + "".join(parts)
        + "</div>"
        + render_material_key(
            [
                ("Chassis (S)", geometry["chassis"]),
                ("Mirror M0 (M)", mirror),
                ("Projector (P)", projector),
            ]
        ),
    )


def _render_chassis_angles(geometry):
    chassis = geometry["chassis"]
    p, beta = geometry["pantoscopic_tilt_deg"], chassis["prism_angle_deg"]
    corners = chassis["corner_angles_deg"]
    # Shorten only the long faces to make the four true corner angles legible.
    slope = math.tan(math.radians(beta))
    span = min(220.0, 60.0 / max(abs(slope), 1.0e-12))
    outline = [
        (220.0, 430.0),
        (220.0, 140.0),
        (220.0 + span, 140.0 + span * slope),
        (220.0 + span, 430.0 + span * slope),
    ]
    parts = [
        _svg_open("chassis-corners", 700.0, 600.0, "All chassis faces and interior corner angles")
    ]
    parts.append(
        _text(
            25.0,
            30.0,
            ["Local chassis section · pantoscopic tilt removed"],
            "start",
            "dimension-label",
        )
    )
    parts.append(_polyline([*outline, outline[0]], "chassis-face"))
    for index, point in enumerate(outline):
        previous, following = outline[index - 1], outline[(index + 1) % 4]
        start = math.degrees(math.atan2(point[1] - previous[1], previous[0] - point[0]))
        end = math.degrees(math.atan2(point[1] - following[1], following[0] - point[0]))
        sweep = (end - start + 180.0) % 360.0 - 180.0
        radius = min(38.0, span / 4.0)
        parts.append(_angle_arc(point, radius, *sorted((start, start + sweep)), "panto-angle"))
        symbol = "γ" + "ABCD"[index]
        label = _polar_point(point, radius + 26.0, start + sweep / 2.0)
        parts.append(_text(label[0], label[1] + 5.0, [symbol], "middle", "dimension-label"))
        dx, dy = ((-16.0, 22.0), (-16.0, -12.0), (16.0, -30.0), (16.0, 22.0))[index]
        parts.append(
            _text(point[0] + dx, point[1] + dy, ["ABCD"[index]], "middle", "dimension-label")
        )
    for first, second, label, text_point in (
        (0, 1, ["AB · back main face", "Parallel to S"], (25.0, 285.0)),
        (3, 2, ["DC · eye-facing face", "Parallel to S"], (485.0, 285.0)),
        (1, 2, ["BC · entry end face", "Parallel to E"], (470.0, 65.0)),
        (0, 3, ["AD · lower end face", "Parallel to E"], (470.0, 470.0)),
    ):
        midpoint = tuple((outline[first][axis] + outline[second][axis]) / 2.0 for axis in (0, 1))
        parts.append(_label_leader(midpoint, text_point, label))
    b = outline[1]
    parts.append(_line(b, (b[0] + span, b[1]), "normal-vector"))
    parts.append(_text(230.0, 112.0, ["n · local main-face normal"], "start", "normal-label"))
    parts.append(
        _labelled_angle(b, min(105.0, span * 0.65), -beta, 0.0, "β", (350.0, 200.0), "normal-angle")
    )
    parts.append(
        _text(
            25.0,
            540.0,
            [
                f"γA = γC = 90° + β = {_angle(corners['A'])}°",
                f"γB = γD = 90° − β = {_angle(corners['B'])}°",
                "Main faces shortened for clarity; corner angles are drawn to scale.",
            ],
            "start",
            "dimension-label",
        )
    )
    parts.append(_svg_close())
    local_plot = "".join(parts)

    origin = (250.0, 340.0)
    tau = chassis["end_face_world_angle_deg"]
    parts = [
        _svg_open("chassis-world-angles", 700.0, 600.0, "Chassis face directions in world Y–Z")
    ]
    parts.append(
        _text(
            25.0, 30.0, ["World directions · pantoscopic tilt included"], "start", "dimension-label"
        )
    )
    for angle, length, style, label, label_point in (
        (90.0, 260.0, "construction", "Y · world +Y", (285.0, 80.0)),
        (90.0 + p, 220.0, "physical chassis", "S · main faces AB / DC", (25.0, 65.0)),
        (0.0, 330.0, "construction", "Z · world +Z", (590.0, 345.0)),
        (p, 290.0, "normal-vector", "N · main-face normal", (410.0, 190.0)),
        (tau, 290.0, "end-face", "E · end faces BC / AD", (410.0, 460.0)),
    ):
        endpoint = _polar_point(origin, length, angle)
        parts.append(_line(origin, endpoint, style))
        parts.append(_label_leader(endpoint, label_point, [label]))
    for radius, start, end, symbol, label, style in (
        (90.0, 90.0, 90.0 + p, "p", (290.0, 260.0), "panto-angle"),
        (145.0, tau, p, "β", (365.0, 405.0), "normal-angle"),
        (230.0, 0.0, tau, "τ", (545.0, 400.0), "end-angle"),
    ):
        parts.append(_labelled_angle(origin, radius, start, end, symbol, label, style))
    parts.append(_circle(origin, 3.5, "center-point"))
    parts.append(
        _text(
            25.0,
            520.0,
            [
                f"p = {_angle(p)}°   (Y → S, also Z → N)",
                f"β = {_angle(beta)}°   (E → N); S is perpendicular to N",
                f"τ = p − β = {_angle(tau)}°   (Z → E)",
                "Signed angles are positive counterclockwise; τ < 0 lies below +Z.",
            ],
            "start",
            "dimension-label",
        )
    )
    parts.append(_svg_close())
    return _figure(
        "chassis-angle-detail",
        "L · All chassis face and corner angles",
        "A–D identify the four side-section corners. Local face angles stay fixed when the chassis tilts by p.",
        '<div class="chassis-angle-grid"><div class="system-detail-scroll">'
        + local_plot
        + '</div><div class="system-detail-scroll">'
        + "".join(parts)
        + "</div></div>"
        + render_material_key([("Chassis", chassis)], include_coatings=True),
    )


def _render_mirrors(geometry):
    width, height = 700.0, 470.0
    prefix = "system-mirrors"
    mirrors = geometry["mirrors"][:2]
    points = [point for mirror in mirrors for point in mirror["segment_zy_mm"]]
    transform, _ = _fit_transform(points, width, height, 185.0, 100.0)
    parts = [_svg_open(prefix, width, height, "Mirror heights and pitch in the system side view")]
    for mirror in mirrors:
        segment = [transform(point) for point in mirror["segment_zy_mm"]]
        center = transform(mirror["center_zy_mm"])
        parts.append(_line(*segment, "physical thick"))
        parts.append(_circle(center, 3.5, "center-point"))
        parts.append(
            _text(
                segment[1][0] - 12.0, segment[1][1] - 15.0, [mirror["label"]], "end", "mirror-label"
            )
        )
    first = mirrors[0]
    segment = [transform(point) for point in first["segment_zy_mm"]]
    parts.append(
        _offset_dimension(
            prefix,
            *segment,
            -40.0,
            ["Mirror height", f"h = {_short(first['height_mm'])} mm"],
            (22.0, height / 2.0 - 45.0),
        )
    )
    if len(mirrors) > 1:
        pitch = geometry["mirror_pitches"][0]
        centers = [transform(point) for point in pitch["segment_zy_mm"]]
        parts.append(_line(*centers, "construction"))
        parts.append(
            _offset_dimension(
                prefix,
                *centers,
                -95.0,
                ["Center pitch along chassis", f"s = {_short(pitch['pitch_mm'])} mm"],
                (450.0, height / 2.0 + 20.0),
            )
        )
    parts.append(
        _text(
            width / 2.0,
            height - 45.0,
            [
                f"First mirror width (X): {_short(first['width_mm'])} mm; plane lean p + α = {_angle(first['plane_lean_deg'])}°",
                "Dimensions and actual placements for every mirror are listed below.",
            ],
            "middle",
            "plane-label",
        )
    )
    parts.append(_svg_close())
    return _figure(
        "system-mirror-detail",
        "K · Mirror dimensions in side view",
        "Enlarged first pair at its actual world orientation; dimensions are measured in the part planes",
        '<div class="system-detail-scroll">'
        + "".join(parts)
        + "</div>"
        + render_material_key(
            [(mirror["label"], mirror) for mirror in mirrors], include_coatings=True
        ),
    )


def _render_mirror_tip_clearances(geometry):
    box, chassis = geometry["mirror_tip_box"], geometry["chassis"]
    gaps = box["clearances_mm"]
    key_rows = [
        ("B_n", "Box thickness along n", _mm(box["normal_span_mm"])),
        ("B_s", "Box length along s", _mm(box["length_mm"])),
        ("B_x", "Box width along X", _mm(box["width_x_mm"])),
    ]
    for symbol, key, label in (
        ("tW", "world_layer", "World-side layer"),
        ("tE", "eye_layer", "Eye-side layer"),
        ("dP", "projector_offset", "Projector-side offset to P"),
        ("dF", "far_offset", "Far-side offset to F"),
    ):
        tip = box["limiting_tips"][key]
        key_rows.append((symbol, label + (f" · {tip}" if tip else ""), _mm(gaps[key])))
    inner = box["inner_length_mm"]
    comparisons = [
        ("Normal thickness n", chassis["thickness_mm"], box["normal_span_mm"], "t = tW + B_n + tE"),
        ("Length s between P and F", inner, box["length_mm"], "L_in = dP + B_s + dF"),
        ("Main-face length s", chassis["length_mm"], box["length_mm"], "L = L_in + |shear|"),
        (
            "Full outer extent s",
            chassis["local_y_extent_mm"],
            box["length_mm"],
            "L_out = L + |shear|",
        ),
        ("Width X (out of page)", chassis["width_mm"], box["width_x_mm"], "W − B_x"),
    ]
    comparison_rows = [
        (
            label,
            _mm(size),
            _mm(box_size),
            _mm(size - box_size) if size is not None else "—",
            f"{100.0 * box_size / size:.1f}%" if size and size > 0.0 else "—",
            relationship,
        )
        for label, size, box_size, relationship in comparisons
    ]
    tip_rows = [
        (
            tip["label"],
            *(_mm(value) for value in tip["point_ns_mm"]),
            *(
                _mm(tip["clearances_mm"][key])
                for key in ("world_layer", "eye_layer", "projector_offset", "far_offset")
            ),
        )
        for tip in box["tips"]
    ]
    datum_note = (
        "P is the projector-side reference and F is the far-side reference. Each is "
        "perpendicular to the long chassis faces, through the inward-most end corner, "
        "and spans the full thickness inside the chassis. Their separation L_in excludes "
        "the slanted end wedges."
        if box["end_datums"]
        else "The end shear leaves no full-thickness rectangle inside the chassis. "
        "Perpendicular internal end references P and F, and their offsets, are therefore unavailable."
    )
    figure = _figure(
        "mirror-tip-detail",
        "M · Mirror-tip boundary rectangle and chassis clearances",
        "The teal rectangle touches the outermost mirror-plane tips; its sides follow the chassis at pantoscopic tilt p",
        '<div class="mirror-tip-grid"><div class="system-detail-scroll">'
        + _render_tip_box(geometry)
        + render_material_key(
            [("Chassis", chassis)] + [(mirror["label"], mirror) for mirror in geometry["mirrors"]]
        )
        + '</div><div class="mirror-tip-summary"><div class="system-detail-scroll">'
        + _render_normal_layers(geometry)
        + "</div>"
        + render_material_key(
            [("Chassis / normal layers", chassis), ("Mirror M0", geometry["mirrors"][0])],
            include_coatings=True,
        )
        + _table(
            "Box dimensions and minimum clearances",
            ["Symbol", "Dimension / limiting tip", "mm"],
            key_rows,
        )
        + f"<p>{datum_note}</p>"
        + "<p>All distances are signed: a negative layer crosses a main face; a negative "
        "end offset crosses its internal reference. A negative end offset alone does not "
        "mean a mirror crosses the slanted end face.</p>" + "</div></div>",
    )
    return (
        figure
        + '<div class="system-side-tables">'
        + _table(
            "Chassis sizes relative to the mirror-tip box",
            [
                "Direction / extent",
                "Chassis (mm)",
                "Box (mm)",
                "Chassis − box (mm)",
                "Box / chassis",
                "Relationship",
            ],
            comparison_rows,
        )
        + "<p>The boundary follows all mirror-plane tips, including offsets between mirrors. "
        "The optical planes exclude the mirror-volume extrusion. X width includes each mirror’s "
        "saved X position. Main-face length and full outer extent include the end shear differently; "
        "the dimension chain dP + B_s + dF uses L_in only.</p>"
        + _table(
            "Distances from every mirror tip to chassis faces and end references",
            [
                "Tip",
                "n (mm)",
                "s (mm)",
                "World tW (mm)",
                "Eye tE (mm)",
                "To P · dP (mm)",
                "To F · dF (mm)",
            ],
            tip_rows,
        )
        + "<p>For each mirror, tip a has the lower s coordinate and tip b the higher s coordinate. "
        "Layer distances are perpendicular to the long faces; end offsets run along s, "
        "perpendicular to P and F. The plot key gives the minimum over all tips.</p></div>"
    )


def _render_tip_box(geometry):
    width, height = 700.0, 860.0
    prefix = "mirror-tip-box"
    box, chassis = geometry["mirror_tip_box"], geometry["chassis"]
    corners = chassis["drawing"]["cross_section_zy_mm"]
    transform, _ = _fit_transform(corners + box["outline_ns_mm"], width, 800.0, 220.0, 80.0)
    outline = [transform(point) for point in corners]
    boundary = [transform(point) for point in box["outline_ns_mm"]]
    left = min(point[0] for point in outline + boundary)
    right = max(point[0] for point in outline + boundary)
    parts = [
        _svg_open(
            prefix,
            width,
            height,
            "Mirror-tip box, chassis layers and perpendicular internal end references",
        )
    ]
    parts.append(_polyline([*outline, outline[0]], "chassis-face"))
    parts.append(_polyline([*boundary, boundary[0]], "tip-boundary"))
    for index in range(0, len(box["tips"]), 2):
        tips = box["tips"][index : index + 2]
        points = [transform(tip["point_ns_mm"]) for tip in tips]
        parts.append(_line(*points, "physical"))
        for tip in tips:
            point = transform(tip["point_ns_mm"])
            to_right = point[0] >= (boundary[0][0] + boundary[2][0]) / 2.0
            x = right + 22.0 if to_right else left - 22.0
            y = point[1] + 20.0 if tip["label"].endswith("a") else point[1] - 10.0
            leader_x = x - 6.0 if to_right else x + 6.0
            parts.append(
                _polyline(
                    [point, (leader_x, point[1]), (leader_x, y - 5.0)], "construction extension"
                )
            )
            parts.append(_circle(point, 3.0, "tip-point"))
            parts.append(
                _text(x, y, [tip["label"]], "start" if to_right else "end", "mirror-label")
            )

    parts.append(
        _offset_dimension(
            prefix,
            *outline[:2],
            -190.0,
            ["L", f"{_short(chassis['length_mm'])} mm"],
            (max(18.0, left - 260.0), height / 2.0 - 70.0),
        )
    )
    parts.append(
        _offset_dimension(
            prefix,
            *boundary[:2],
            left - boundary[0][0] - 90.0,
            ["B_s", f"{_short(box['length_mm'])} mm"],
            (left - 165.0, (boundary[0][1] + boundary[1][1]) / 2.0 + 35.0),
        )
    )
    for key, symbol, edge, style in (
        ("projector", "P", 2 if box["projector_end"] == "upper" else 3, "projector-datum"),
        ("far", "F", 3 if box["projector_end"] == "upper" else 2, "far-datum"),
    ):
        if key not in box["end_datums"]:
            continue
        datum = [transform(point) for point in box["end_datums"][key]["segment_ns_mm"]]
        parts.append(_line(*datum, style))
        y = datum[0][1]
        box_y = boundary[edge][1]
        parts.append(
            _text(left - 22.0, y - 9.0 if y < box_y else y + 26.0, [symbol], "end", "line-label")
        )
        # A right-angle marker identifies the perpendicular to either main face.
        sign = 1.0 if y < box_y else -1.0
        parts.append(
            _polyline(
                [
                    (datum[0][0], y + sign * 9.0),
                    (datum[0][0] + 9.0, y + sign * 9.0),
                    (datum[0][0] + 9.0, y),
                ],
                style,
            )
        )
        dim_x = right + 105.0
        start, end = (dim_x, y), (dim_x, box_y)
        parts.extend(_extension_lines(datum[1], start, boundary[edge], end))
        if abs(y - box_y) >= 24.0:
            parts.append(_dimension(prefix, start, end, [], 0.0, 0.0))
        else:
            # Short clearances use end ticks so overlapping arrowheads cannot hide the gap.
            parts.append(_line(start, end, "dimension"))
            parts.extend(_line((dim_x - 6.0, v), (dim_x + 6.0, v), "dimension") for v in (y, box_y))
        parts.append(
            _text(
                dim_x + 18.0,
                (y + box_y) / 2.0 - 10.0,
                ["d" + symbol, _mm(box["clearances_mm"][key + "_offset"]) + " mm"],
                "start",
                "dimension-label",
            )
        )

    parts.append(
        _text(width / 2.0, 28.0, ["Chassis frame · true side lengths"], "middle", "line-label")
    )
    origin = (505.0, 780.0)
    parts.append(_arrow(prefix, origin, (565.0, 780.0), "axis"))
    parts.append(_arrow(prefix, origin, (505.0, 725.0), "axis"))
    parts.append(_text(577.0, 785.0, ["+n"], "start", "plane-label"))
    parts.append(_text(492.0, 719.0, ["+s"], "end", "plane-label"))
    parts.append(
        _text(
            30.0,
            815.0,
            [
                f"Rotate this frame by p = {_angle(geometry['pantoscopic_tilt_deg'])}° in world Y–Z.",
                "s follows the long faces; n is their perpendicular. All dimensions in mm.",
            ],
            "start",
            "plane-label",
        )
    )
    parts.append(_svg_close())
    return "".join(parts)


def _render_normal_layers(geometry):
    width = 700.0
    prefix = "mirror-normal-layers"
    box, chassis = geometry["mirror_tip_box"], geometry["chassis"]
    corners = chassis["drawing"]["cross_section_zy_mm"]
    n_low, n_high = corners[0][0], corners[2][0]
    b_low, b_high = box["bounds_mm"]["n_min"], box["bounds_mm"]["n_max"]
    low, high = min(n_low, b_low), max(n_high, b_high)
    mirror = geometry["mirrors"][0]
    tips = [tip for tip in box["tips"] if tip["mirror"] == mirror["label"]]
    s_low, s_high = sorted(tip["point_ns_mm"][1] for tip in tips)
    # Use one scale for n and s so the mirror keeps its saved angle to the chassis.
    scale = min(560.0 / (high - low), 300.0 / max(s_high - s_low, 1.0e-9))
    section_top = 180.0
    section_bottom = section_top + max(160.0, (s_high - s_low) * scale + 60.0)

    def x(value):
        return width / 2.0 + (value - (low + high) / 2.0) * scale

    eye_right = box["face_n_mm"]["eye"] == n_high
    left_chassis, right_chassis = ("C_W", "C_E") if eye_right else ("C_E", "C_W")
    left_box, right_box = ("B_W", "B_E") if eye_right else ("B_E", "B_W")
    measurements = (
        (
            n_low,
            b_low,
            "tW" if eye_right else "tE",
            box["clearances_mm"]["world_layer" if eye_right else "eye_layer"],
            left_chassis + " ↔ " + left_box,
        ),
        (b_low, b_high, "B_n", box["normal_span_mm"], "B_W ↔ B_E"),
        (
            b_high,
            n_high,
            "tE" if eye_right else "tW",
            box["clearances_mm"]["eye_layer" if eye_right else "world_layer"],
            right_box + " ↔ " + right_chassis,
        ),
    )
    # Separate rows keep zero, narrow and overlapping negative intervals legible.
    stacked = any(
        value < 0.0 or x(second) - x(first) < 110.0
        for first, second, _symbol, value, _planes in measurements
    )
    dimension_y = section_bottom + 45.0
    notes_y = dimension_y + (180.0 if stacked else 0.0) + 100.0
    height = notes_y + 100.0
    parts = [
        _svg_open(
            prefix,
            width,
            height,
            "Enlarged normal section with chassis reference planes, mirror-tip boundary planes and a mirror",
        )
    ]
    for first, second, style in ((n_low, n_high, "chassis-face"), (b_low, b_high, "tip-boundary")):
        points = [
            (x(first), section_top),
            (x(first), section_bottom),
            (x(second), section_bottom),
            (x(second), section_top),
        ]
        parts.append(_polyline([*points, points[0]], style))
    parts.append(
        _text(width / 2.0, 28.0, ["Normal layers · enlarged section"], "middle", "line-label")
    )
    parts.extend(
        _extension_lines(
            (x(n_low), section_top), (x(n_low), 75.0), (x(n_high), section_top), (x(n_high), 75.0)
        )
    )
    parts.append(
        _dimension(
            prefix,
            (x(n_low), 75.0),
            (x(n_high), 75.0),
            [f"Chassis t = {_short(chassis['thickness_mm'])} mm · C_W ↔ C_E"],
            width / 2.0,
            58.0,
        )
    )
    planes = sorted(
        (
            (n_low, left_chassis, "physical chassis"),
            (n_high, right_chassis, "physical chassis"),
            (b_low, left_box, "tip-boundary"),
            (b_high, right_box, "tip-boundary"),
        )
    )
    for index, (n, symbol, style) in enumerate(planes):
        plane_x = x(n)
        parts.append(
            _line((plane_x, section_top - 15.0), (plane_x, section_bottom + 10.0), style).replace(
                "<line ", f'<line id="{prefix}-{symbol}" ', 1
            )
        )
        label_x = 80.0 + 180.0 * index
        parts.append(
            _polyline(
                [(label_x, 133.0), (label_x, 145.0), (plane_x, section_top - 15.0)], "angle-leader"
            )
        )
        parts.append(_text(label_x, 123.0, [symbol], "middle", "line-label"))

    mirror_points = [
        (
            x(tip["point_ns_mm"][0]),
            (section_top + section_bottom) / 2.0
            - (tip["point_ns_mm"][1] - (s_low + s_high) / 2.0) * scale,
        )
        for tip in tips
    ]
    parts.append(_line(*mirror_points, "physical thick"))
    for index, point in enumerate(mirror_points):
        parts.append(_circle(point, 3.5, "tip-point"))
        right_half = point[0] >= (x(b_low) + x(b_high)) / 2.0
        parts.append(
            _text(
                point[0] + (-12.0 if right_half else 12.0),
                point[1] + (20.0 if index == 0 else -10.0),
                [tips[index]["label"]],
                "end" if right_half else "start",
                "line-label",
            )
        )

    for row, (first, second, symbol, value, reference) in enumerate(measurements):
        center = (x(first) + x(second)) / 2.0
        y = dimension_y + (90.0 * row if stacked else 0.0)
        start, end = (x(first), y), (x(second), y)
        parts.extend(
            _extension_lines((x(first), section_bottom), start, (x(second), section_bottom), end)
        )
        if abs(end[0] - start[0]) >= 24.0:
            parts.append(_dimension(prefix, start, end, [], 0.0, 0.0))
        else:
            parts.append(_line(start, end, "dimension"))
            parts.extend(_line((u, y - 6.0), (u, y + 6.0), "dimension") for u in (start[0], end[0]))
        parts.append(
            _text(
                width / 2.0 if stacked else center,
                y + 28.0,
                [symbol, _mm(value) + " mm", reference],
                "middle",
                "dimension-label",
            )
        )
    parts.append(
        _text(
            width / 2.0,
            notes_y,
            [
                "C_W / C_E · world-side / eye-side chassis planes",
                "B_W / B_E · planes through the outermost mirror tips",
            ],
            "middle",
            "plane-label",
        )
    )
    parts.append(
        _text(
            width / 2.0,
            notes_y + 48.0,
            [
                f"{mirror['label']} mirror plane · α = {_angle(mirror['plane_to_chassis_deg'])}° to the chassis planes",
                f"Chassis frame: p = {_angle(geometry['pantoscopic_tilt_deg'])}° removed; equal scale along n and s.",
                "Local section cropped along s; layer dimensions use the full mirror-tip box.",
            ],
            "middle",
            "plane-label",
        )
    )
    parts.append(_svg_close())
    return "".join(parts)


def _mm(value):
    return _short(value) if value is not None else "—"


def _render_tables(geometry):
    p = geometry["pantoscopic_tilt_deg"]
    chassis, source, pupil = geometry["chassis"], geometry["projector"], geometry["pupil"]
    corners = chassis["corner_angles_deg"]
    chassis_angles = [
        ("p", "Y → S: world vertical to either main face; also Z → N", "p", _angle(p)),
        ("ψ", "Upward main-face direction S from world +Z", "90° + p", _angle(90.0 + p)),
        (
            "β",
            "E → N: end face to main-face normal (signed prism angle)",
            "β",
            _angle(chassis["prism_angle_deg"]),
        ),
        (
            "τ",
            "Z → E: either end face from world +Z",
            "p − β",
            _angle(chassis["end_face_world_angle_deg"]),
        ),
        ("γA", "Interior corner A: AB with AD", "90° + β", _angle(corners["A"])),
        ("γB", "Interior corner B: BA with BC", "90° − β", _angle(corners["B"])),
        ("γC", "Interior corner C: CB with CD", "90° + β", _angle(corners["C"])),
        ("γD", "Interior corner D: DC with DA", "90° − β", _angle(corners["D"])),
        ("S / N", "Each main face with its normal", "Perpendicular", "90.000"),
        ("AB / DC", "Back and eye-facing main faces", "Parallel", "0.000"),
        ("BC / AD", "Entry and lower end faces", "Parallel", "0.000"),
        (
            "X− / X+",
            "The two side faces perpendicular to X (out of this view)",
            "Parallel",
            "0.000",
        ),
        (
            "X± / AB, BC, CD, DA",
            "Each X side face with every adjoining main or end face",
            "Perpendicular",
            "90.000",
        ),
        ("Rx", "Saved chassis rotation about world X", "−p", _angle(chassis["tilt_x_deg"])),
        ("Ry / Rz", "Saved chassis rotations about world Y / Z", "0° / 0°", "0.000 / 0.000"),
    ]
    angles = [
        ("Chassis plane S from world +Y", "p", _angle(p)),
        (
            "Projector axis from world −Y toward +Z",
            f"p + δ; δ = {_angle(source['axis_to_chassis_deg'])}°",
            _angle(source["axis_tilt_deg"]),
        ),
        (
            "End face E from world +Z",
            f"τ = p − β; β = {_angle(chassis['prism_angle_deg'])}°",
            _angle(chassis["end_face_world_angle_deg"]),
        ),
        ("Pupil plane from world +Y", "ε (fixed world plane)", _angle(pupil["plane_lean_deg"])),
        ("Pupil plane relative to chassis", "ε − p", _angle(pupil["plane_to_chassis_deg"])),
    ]
    if geometry["aperture"]:
        aperture = geometry["aperture"]
        face_angle = (aperture["plane_lean_deg"] + 180.0) % 180.0 - 90.0
        relative = (face_angle - p + 90.0) % 180.0 - 90.0
        angles.append(
            ("Aperture plane from world +Z", f"p + κ; κ = {_angle(relative)}°", _angle(face_angle))
        )
    mirror_rows = [
        (
            item["label"] + " · " + item["name"],
            material_label(item),
            coating_label(item) or "Not assigned",
            _short(item["width_mm"]),
            _short(item["height_mm"]),
            _angle(item["plane_to_chassis_deg"]),
            _angle(item["plane_lean_deg"]),
            _short(item["center_zy_mm"][1]),
            _short(item["center_zy_mm"][0]),
        )
        for item in geometry["mirrors"]
    ]
    cosine, sine = math.cos(math.radians(p)), math.sin(math.radians(p))
    mirror = geometry["mirrors"][0]
    angle = math.radians(mirror["plane_lean_deg"])
    projection_rows = [
        (
            "Chassis length L (+s)",
            _short(chassis["length_mm"]),
            "L cos p",
            _short(chassis["length_mm"] * cosine),
            "−L sin p",
            _short(-chassis["length_mm"] * sine),
        ),
        (
            "Chassis thickness t (+n)",
            _short(chassis["thickness_mm"]),
            "t sin p",
            _short(chassis["thickness_mm"] * sine),
            "t cos p",
            _short(chassis["thickness_mm"] * cosine),
        ),
        (
            "First mirror height h (upward)",
            _short(mirror["height_mm"]),
            "h cos(p + α)",
            _short(mirror["height_mm"] * math.cos(angle)),
            "−h sin(p + α)",
            _short(-mirror["height_mm"] * math.sin(angle)),
        ),
    ]
    positions = []
    for name, item in [("Projector", source), ("Pupil", pupil)]:
        values = item["chassis_coordinates_mm"]
        positions.append((name, _short(values["s"]), _short(values["n"]), _short(values["x"])))
    gap = geometry["pupil_gap"]
    gap_note = (
        f"At the pupil-center Y, the world-Z separation from the eye-facing chassis "
        f"face to the pupil is <strong>{_short(gap['distance_mm'])} mm</strong>."
        if gap is not None
        else "The pupil-center Y is outside the eye-facing chassis face, so a horizontal gap is not defined there."
    )
    pitch_rows = [
        (
            item["from"] + " → " + item["to"],
            _short(item["pitch_mm"]),
            _short(item["delta_y_mm"]),
            _short(item["delta_z_mm"]),
            f"{item['normal_offset_mm']:.6f}",
        )
        for item in geometry["mirror_pitches"]
    ]
    result = (
        '<div class="system-side-tables">'
        + _table(
            "Chassis angle key · all six faces",
            ["Symbol / lines", "Meaning", "Relationship", "Angle (deg)"],
            chassis_angles,
        )
        + "<p>AB and DC are the two long main faces; BC and AD are the end faces. "
        "The other two faces close the chassis along X. The four interior angles γA–γD "
        "also give the internal dihedral angles along the corresponding X edges. "
        "Changing p rotates the chassis as a whole; β and the interior corner angles stay fixed. "
        "The signed direction angles use counterclockwise as positive in the +Z-right, +Y-up view.</p>"
        + _table("Angular dimensions", ["Reference", "Relationship", "Angle (deg)"], angles)
        + _table(
            "Dimensions projected using p",
            [
                "Part dimension",
                "Length (mm)",
                "ΔY expression",
                "ΔY (mm)",
                "ΔZ expression",
                "ΔZ (mm)",
            ],
            projection_rows,
        )
        + _table(
            "All mirror planes",
            [
                "Mirror",
                "Body material",
                "Surface coating",
                "Width X (mm)",
                "Height h (mm)",
                "α from chassis (deg)",
                "p + α from +Y (deg)",
                "Center Y (mm)",
                "Center Z (mm)",
            ],
            mirror_rows,
        )
        + "<p>Mirror-plane angles are modulo 180°. For parallel mirror centers, "
        "a downward pitch s gives ΔY = −s cos p and ΔZ = s sin p. The following "
        "table retains the measured placements and any normal offset.</p>"
        + _table(
            "Adjacent mirror center dimensions",
            ["Pair", "Pitch s (mm)", "ΔY (mm)", "ΔZ (mm)", "Normal offset (mm)"],
            pitch_rows,
        )
        + "<p>C is the saved chassis origin. Coordinates along the chassis and toward "
        "its eye-facing normal are s = (Y − Yc) cos p − (Z − Zc) sin p and "
        "n = (Y − Yc) sin p + (Z − Zc) cos p. These are coordinate relationships "
        "for the saved geometry; the pupil stays fixed in the world frame.</p>"
        + _table(
            "Main-part positions relative to C",
            ["Part", "Along chassis s (mm)", "Normal n (mm)", "Out-of-page ΔX (mm)"],
            positions,
        )
        + f"<p>{gap_note}</p></div>"
    )
    return result


def _offset_dimension(prefix, start, end, offset, lines, label):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length <= 1.0e-9:
        return ""
    shift = (-dy * offset / length, dx * offset / length)
    first = (start[0] + shift[0], start[1] + shift[1])
    second = (end[0] + shift[0], end[1] + shift[1])
    return "".join(_extension_lines(start, first, end, second)) + _dimension(
        prefix, first, second, lines, *label, anchor="start"
    )


def _polar_point(origin, radius, angle_deg):
    angle = math.radians(angle_deg)
    return origin[0] + radius * math.cos(angle), origin[1] - radius * math.sin(angle)


def _label_leader(point, label, lines):
    # Attach outside the text block so leaders cannot strike through a face name.
    right_edge = label[0] + 8.0 * max(len(str(line)) for line in lines)
    leader_x = right_edge + 8.0 if right_edge < point[0] - 16.0 else label[0] - 10.0
    return _polyline(
        [point, (leader_x, point[1]), (leader_x, label[1] - 5.0)], "angle-leader"
    ) + _text(*label, lines, "start", "line-label")


def _labelled_angle(origin, radius, start, end, symbol, label, style):
    arc = (
        _angle_arc(origin, radius, *sorted((start, end)), style)
        if abs(end - start) > 1.0e-9
        else ""
    )
    midpoint = _polar_point(origin, radius, (start + end) / 2.0)
    return (
        arc
        + _line(midpoint, (label[0] - 7.0, label[1] - 5.0), "angle-leader")
        + _circle(midpoint, 2.0, "center-point")
        + _text(*label, [symbol], "start", "angle-symbol")
    )


def _callout(point, label, lines, style):
    end = (label[0], label[1] + 18.0 * len(lines))
    return _polyline([point, (end[0], point[1]), end], "construction extension") + _text(
        *label, lines, "start", style
    )


def _arrow(prefix, start, end, style):
    line = _line(start, end, style)
    return line.replace("></line>", f' marker-end="url(#{prefix}-arrow)"></line>')


def _table(title, headings, rows):
    header = "".join(f'<th scope="col">{html.escape(label)}</th>' for label in headings)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(str(value))}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return (
        f'<section class="subtable"><h3>{html.escape(title)}</h3>'
        f"<table><thead><tr>{header}</tr></thead><tbody>{body}</tbody></table></section>"
    )
