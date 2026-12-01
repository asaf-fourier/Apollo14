"""Inline SVG presentation for the model report's mirror-geometry tab."""

import html
import math

# Numeric literals in this module place labels and panels inside SVG view
# boxes. Every optical length and angle comes from the calculated geometry
# mapping; the presentation layer does not carry a nominal Perseus dimension.


def render_mirror_geometry_tab(geometry):
    """Return the tab button and panel HTML for calculated geometry."""
    if geometry is None:
        return "", ""
    button = (
        '<button id="tab-mirror-geometry" class="report-tab" type="button" '
        'role="tab" aria-selected="false" aria-controls="mirror-geometry" '
        'tabindex="-1">Mirror geometry</button>'
    )
    panel = (
        '<section id="mirror-geometry" class="tab-panel mirror-geometry" '
        'role="tabpanel" aria-labelledby="tab-mirror-geometry">'
        + _render_intro(geometry)
        + '<div class="mirror-plot-grid">'
        + _render_full_stack(geometry)
        + _render_adjacent_detail(geometry)
        + _render_spacing_detail(geometry)
        + _render_angle_detail(geometry)
        + _render_face_detail(geometry)
        + "</div>"
        + _render_geometry_tables(geometry)
        + "</section>"
    )
    return button, panel


def _render_intro(geometry):
    return (
        '<div class="mirror-intro">'
        '<div><h2>Dimensioned 2D mirror geometry</h2>'
        '<p>The mirror-center pitch is the vertical datum, parallel to the main '
        'chassis plane in this cross-section. Rigid-body chassis and projector '
        'angles therefore do not change these relative dimensions. All labels '
        'are calculated from the serialized values captured from '
        '<code>{}</code> during bundle creation.</p></div>'
        '<div class="line-key" aria-label="Drawing line convention">'
        '<span><i class="line-sample physical"></i>physical mirror plane</span>'
        '<span><i class="line-sample dimension"></i>dimension or vector</span>'
        '<span><i class="line-sample construction"></i>datum or construction</span>'
        "</div></div>"
    ).format(html.escape(geometry["source"]))


def _render_full_stack(geometry):
    width, height = 410.0, 760.0
    centers = geometry["drawing"]["centers_uv_mm"]
    top = geometry["drawing"]["top_tips_uv_mm"]
    low = geometry["drawing"]["low_tips_uv_mm"]
    pitch = geometry["mirror_center_pitch_mm"]
    plane_margin = max(0.45, pitch * 0.35)
    min_v = min(point[1] for point in top + low) - plane_margin
    max_v = max(point[1] for point in top + low) + plane_margin
    top_u = top[0][0]
    low_u = low[0][0]
    dimension_u = low_u + max(1.1, geometry["mirror_tip_plane_separation_mm"] * 0.85)
    fitting_points = top + low + [
        [top_u - 0.75, min_v],
        [dimension_u + 0.55, max_v],
    ]
    transform, _ = _fit_transform(fitting_points, width, height, 36.0, 76.0)
    parts = [_svg_open("stack", width, height)]

    parts.append(_line(transform([0.0, min_v]), transform([0.0, max_v]), "construction"))
    parts.append(_line(transform([top_u, min_v]), transform([top_u, max_v]), "construction plane"))
    parts.append(_line(transform([low_u, min_v]), transform([low_u, max_v]), "construction plane"))
    for index in range(len(centers)):
        center = centers[index]
        top_tip = top[index]
        low_tip = low[index]
        parts.append(_line(transform(top_tip), transform(low_tip), "physical thick"))
        parts.append(_circle(transform(center), 3.1, "center-point"))
        label_point = transform(top_tip)
        parts.append(_text(label_point[0] - 8.0, label_point[1] - 7.0, [f"M{index}"], "end", "mirror-label"))

    plane_y = 48.0
    plane_start = (transform([top_u, 0.0])[0], plane_y)
    plane_end = (transform([low_u, 0.0])[0], plane_y)
    parts.extend(_extension_lines(transform([top_u, max_v]), plane_start, transform([low_u, max_v]), plane_end))
    parts.append(
        _dimension(
            "stack",
            plane_start,
            plane_end,
            [
                "T-tip plane ↔ L-tip plane",
                "{} mm".format(_length(geometry["mirror_tip_plane_separation_mm"])),
            ],
            (plane_start[0] + plane_end[0]) / 2.0,
            17.0,
        )
    )

    span_start = transform(centers[0])
    span_end = transform(centers[-1])
    span_x = transform([dimension_u, 0.0])[0]
    dim_start = (span_x, span_start[1])
    dim_end = (span_x, span_end[1])
    parts.extend(_extension_lines(span_start, dim_start, span_end, dim_end))
    parts.append(
        _dimension(
            "stack",
            dim_start,
            dim_end,
            [
                "{} pitches".format(geometry["mirror_count"] - 1),
                "{} mm".format(_length(geometry["stack_center_span_mm"])),
            ],
            span_x + 13.0,
            (dim_start[1] + dim_end[1]) / 2.0,
            anchor="start",
        )
    )
    parts.append(_text(18.0, 132.0, ["T-tip plane", "∥ pitch datum"], "start", "plane-label"))
    parts.append(_text(168.0, height - 26.0, ["L-tip plane ∥ pitch datum"], "start", "plane-label"))
    parts.append(_svg_close())
    return _figure(
        "full-stack",
        "A · Full mirror stack",
        "{} parallel mirrors; out-of-page width {} mm".format(
            geometry["mirror_count"], _short(geometry["mirror_width_mm"])
        ),
        "".join(parts),
    )


def _render_adjacent_detail(geometry):
    width, height = 700.0, 445.0
    centers, top, low = _centered_pair(geometry)
    separation = geometry["mirror_tip_plane_separation_mm"]
    pitch = geometry["mirror_center_pitch_mm"]
    fitting_points = top + low + [[-separation / 2.0 - 1.25, -2.1], [separation / 2.0 + 1.85, 2.1]]
    transform, _ = _fit_transform(fitting_points, width, height, 42.0, 55.0)
    parts = [_svg_open("adjacent", width, height)]

    top_u = top[0][0]
    low_u = low[0][0]
    min_v = min(point[1] for point in top + low) - 0.3
    max_v = max(point[1] for point in top + low) + 0.3
    parts.append(_line(transform([top_u, min_v]), transform([top_u, max_v]), "construction plane"))
    parts.append(_line(transform([low_u, min_v]), transform([low_u, max_v]), "construction plane"))
    for index in range(len(centers)):
        top_tip = top[index]
        low_tip = low[index]
        center = centers[index]
        parts.append(_line(transform(top_tip), transform(low_tip), "physical thick"))
        parts.append(_circle(transform(center), 3.3, "center-point"))

    parts.append(_text(transform(top[0])[0] - 9.0, transform(top[0])[1] - 10.0, ["Mₙ"], "end", "mirror-label"))
    parts.append(_text(transform(low[1])[0] + 9.0, transform(low[1])[1] + 17.0, ["Mₙ₊₁"], "start", "mirror-label"))

    plane_y = 34.0
    plane_start = (transform([top_u, 0.0])[0], plane_y)
    plane_end = (transform([low_u, 0.0])[0], plane_y)
    parts.append(
        _dimension(
            "adjacent",
            plane_start,
            plane_end,
            ["tip-plane separation", f"{_length(separation)} mm"],
            (plane_start[0] + plane_end[0]) / 2.0,
            plane_y + 18.0,
        )
    )

    pitch_x = transform([low_u + 0.92, 0.0])[0]
    pitch_start = (pitch_x, transform(centers[0])[1])
    pitch_end = (pitch_x, transform(centers[1])[1])
    parts.extend(_extension_lines(transform(centers[0]), pitch_start, transform(centers[1]), pitch_end))
    parts.append(
        _dimension(
            "adjacent",
            pitch_start,
            pitch_end,
            ["center pitch s", f"{_length(pitch)} mm"],
            pitch_x + 13.0,
            (pitch_start[1] + pitch_end[1]) / 2.0,
            anchor="start",
        )
    )

    height_start = transform(top[0])
    height_end = transform(low[0])
    parts.append(
        _dimension(
            "adjacent",
            height_start,
            height_end,
            ["mirror height h", "{} mm".format(_length(geometry["mirror_height_mm"]))],
            height_start[0] - 20.0,
            (height_start[1] + height_end[1]) / 2.0,
            anchor="end",
        )
    )

    gap_start = transform(low[0])
    gap_end = transform(top[1])
    elbow = (gap_end[0], gap_start[1])
    parts.append(_polyline([gap_start, elbow, gap_end], "construction endpoint-components"))
    parts.append(_dimension("adjacent", gap_start, gap_end, [], 0.0, 0.0, class_name="opposing"))
    parts.append(_circle(gap_start, 4.0, "opposing-point"))
    parts.append(_circle(gap_end, 4.0, "opposing-point"))
    parts.append(_text(gap_start[0] + 8.0, gap_start[1] - 9.0, ["Lₙ"], "start", "opposing-label"))
    parts.append(_text(gap_end[0] - 8.0, gap_end[1] + 17.0, ["Tₙ₊₁"], "end", "opposing-label"))
    parts.append(
        _label_box(
            40.0,
            height - 102.0,
            [
                "Opposing tips",
                "|Δu| = {} mm".format(_length(abs(geometry["opposing_tip_delta_u_mm"]))),
                "|Δv| = {} mm".format(_length(abs(geometry["opposing_tip_delta_v_mm"]))),
                "d = {} mm".format(_length(geometry["opposing_tip_distance_mm"])),
            ],
            "opposing-box",
        )
    )
    parts.append(_svg_close())
    return _figure(
        "adjacent-detail",
        "B · Adjacent mirrors",
        "Pitch, mirror height, opposing tips, and chassis-parallel tip planes",
        "".join(parts),
    )


def _render_spacing_detail(geometry):
    width, height = 520.0, 445.0
    centers, top, low = _centered_pair(geometry)
    fitting_points = top + low + [[-1.65, -2.0], [1.7, 2.0]]
    transform, scale = _fit_transform(fitting_points, width, height, 45.0, 55.0)
    parts = [_svg_open("spacing", width, height)]
    for index in range(len(top)):
        parts.append(
            _line(transform(top[index]), transform(low[index]), "physical thick")
        )

    top_dimension_x = transform([top[0][0] - 0.28, 0.0])[0]
    top_start = (top_dimension_x, transform(top[0])[1])
    top_end = (top_dimension_x, transform(top[1])[1])
    parts.append(
        _dimension(
            "spacing",
            top_start,
            top_end,
            ["Tₙ → Tₙ₊₁", "{} mm".format(_length(geometry["same_tip_distance_mm"]))],
            top_dimension_x - 12.0,
            (top_start[1] + top_end[1]) / 2.0,
            anchor="end",
        )
    )
    low_dimension_x = transform([low[0][0] + 0.28, 0.0])[0]
    low_start = (low_dimension_x, transform(low[0])[1])
    low_end = (low_dimension_x, transform(low[1])[1])
    parts.append(
        _dimension(
            "spacing",
            low_start,
            low_end,
            ["Lₙ → Lₙ₊₁", "{} mm".format(_length(geometry["same_tip_distance_mm"]))],
            low_dimension_x + 12.0,
            (low_start[1] + low_end[1]) / 2.0,
            anchor="start",
        )
    )

    mirror_up = geometry["drawing"]["mirror_up_uv"]
    mirror_normal = geometry["drawing"]["mirror_normal_uv"]
    start_uv = [
        centers[0][0] - 0.34 * mirror_up[0],
        centers[0][1] - 0.34 * mirror_up[1],
    ]
    center_delta = [centers[1][0] - centers[0][0], centers[1][1] - centers[0][1]]
    signed_spacing = center_delta[0] * mirror_normal[0] + center_delta[1] * mirror_normal[1]
    end_uv = [
        start_uv[0] + signed_spacing * mirror_normal[0],
        start_uv[1] + signed_spacing * mirror_normal[1],
    ]
    normal_start = transform(start_uv)
    normal_end = transform(end_uv)
    parts.append(_dimension("spacing", normal_start, normal_end, [], 0.0, 0.0, class_name="normal-spacing"))
    normal_mid = ((normal_start[0] + normal_end[0]) / 2.0, (normal_start[1] + normal_end[1]) / 2.0)
    parts.append(
        _leader_label(
            normal_mid,
            (width - 132.0, 78.0),
            ["mirror-normal spacing", "{} mm".format(_length(geometry["mirror_normal_spacing_mm"]))],
            "normal-label",
        )
    )

    gap_start = transform(low[0])
    gap_end = transform(top[1])
    parts.append(_dimension("spacing", gap_start, gap_end, [], 0.0, 0.0, class_name="opposing"))
    # Chassis-plane reference through the first low tip.
    chassis_length = 1.25 * scale
    chassis_end = (gap_start[0], gap_start[1] - chassis_length)
    parts.append(_line(gap_start, chassis_end, "construction chassis"))
    parts.append(
        _text(
            gap_start[0] + 15.0,
            gap_start[1] - chassis_length * 0.48,
            ["endpoint vector ↔ chassis plane", "{}°".format(_angle(geometry["opposing_tip_to_chassis_deg"]))],
            "start",
            "angle-label",
        )
    )
    parts.append(
        _label_box(
            24.0,
            height - 74.0,
            [
                "Wafer thickness {} mm".format(_short(geometry["wafer_thickness_mm"])),
                "wafer angle {}°".format(_angle(geometry["wafer_angle_deg"])),
            ],
            "note-box",
        )
    )
    parts.append(_svg_close())
    return _figure(
        "spacing-detail",
        "C · Spacing and endpoint angle",
        "Same-tip pitch, shortest mirror-plane spacing, and chassis reference",
        "".join(parts),
    )


def _render_angle_detail(geometry):
    width, height = 700.0, 390.0
    origin = (225.0, 195.0)
    length = 130.0
    plane_angle = geometry["mirror_plane_to_chassis_deg"]
    normal_angle = geometry["mirror_normal_to_chassis_deg"]
    radians = math.radians(plane_angle)
    plane_end = (
        origin[0] + length * math.sin(radians),
        origin[1] + length * math.cos(radians),
    )
    normal_end = (
        origin[0] + length * math.cos(radians),
        origin[1] - length * math.sin(radians),
    )
    parts = [_svg_open("angles", width, height)]
    parts.append(_line((origin[0], 35.0), (origin[0], height - 35.0), "construction chassis"))
    parts.append(_line(origin, plane_end, "physical angle-ray"))
    parts.append(_dimension("angles", origin, normal_end, [], 0.0, 0.0, class_name="normal-vector"))
    parts.append(_circle(origin, 4.0, "center-point"))
    parts.append(
        _angle_arc(
            origin,
            61.0,
            -90.0,
            -90.0 + plane_angle,
            "mirror-angle",
        )
    )
    parts.append(_angle_arc(origin, 86.0, plane_angle, 90.0, "normal-angle"))
    parts.append(_text(103.0, 57.0, ["vertical pitch datum", "∥ chassis plane"], "start", "plane-label"))
    parts.append(
        _label_box(
            365.0,
            54.0,
            [
                "Mirror plane ↔ chassis plane",
                f"{_angle(plane_angle)}°",
                "",
                "Mirror normal ↔ chassis plane",
                f"{_angle(normal_angle)}°",
            ],
            "angle-box",
        )
    )
    parts.append(
        _label_box(
            365.0,
            240.0,
            [
                "Manufacturing pitch check",
                "{} / sin({}°)".format(
                    _short(geometry["wafer_thickness_mm"]),
                    _angle(geometry["wafer_angle_deg"]),
                ),
                "= {} mm".format(_length(geometry["pitch_from_wafer_mm"])),
            ],
            "note-box",
        )
    )
    parts.append(_svg_close())
    return _figure(
        "angle-detail",
        "D · Chassis-relative angles",
        "Final world angles are intentionally omitted; both values are relative",
        "".join(parts),
    )


def _render_face_detail(geometry):
    width, height = 520.0, 390.0
    face_width = geometry["mirror_width_mm"]
    face_height = geometry["mirror_height_mm"]
    scale = min(350.0 / face_width, 150.0 / face_height)
    drawn_width = face_width * scale
    drawn_height = face_height * scale
    left = (width - drawn_width) / 2.0
    top = 116.0
    parts = [_svg_open("face", width, height)]
    parts.append(
        f'<rect class="mirror-face" x="{_number(left)}" y="{_number(top)}" width="{_number(drawn_width)}" height="{_number(drawn_height)}"></rect>'
    )
    parts.append(_line((left, top + drawn_height / 2.0), (left + drawn_width, top + drawn_height / 2.0), "construction"))
    parts.append(_line((width / 2.0, top), (width / 2.0, top + drawn_height), "construction"))
    width_y = top - 32.0
    parts.append(
        _dimension(
            "face",
            (left, width_y),
            (left + drawn_width, width_y),
            [f"x width = {_short(face_width)} mm"],
            width / 2.0,
            width_y - 12.0,
        )
    )
    height_x = left - 32.0
    parts.append(
        _dimension(
            "face",
            (height_x, top),
            (height_x, top + drawn_height),
            ["mirror height h", f"{_length(face_height)} mm"],
            16.0,
            top + drawn_height + 33.0,
            anchor="start",
        )
    )
    parts.append(_text(width / 2.0, top + drawn_height / 2.0 + 5.0, ["mirror plane"], "middle", "mirror-label"))
    parts.append(
        _text(
            width / 2.0,
            height - 43.0,
            [
                "h · sin({}°) = {} mm tip-plane separation".format(
                    _angle(geometry["mirror_plane_to_chassis_deg"]),
                    _length(geometry["mirror_tip_plane_separation_mm"]),
                )
            ],
            "middle",
            "formula-label",
        )
    )
    parts.append(_svg_close())
    return _figure(
        "face-detail",
        "E · One mirror face",
        "Physical mirror dimensions in its own plane",
        "".join(parts),
    )


def _render_geometry_tables(geometry):
    source_rows = [
        ("Mirror count", geometry["mirror_count"], ""),
        ("Mirror width", _length(geometry["mirror_width_mm"]), "mm"),
        ("Mirror-plane angle from chassis", _angle(geometry["mirror_plane_to_chassis_deg"]), "deg"),
        ("Wafer thickness", _length(geometry["wafer_thickness_mm"]), "mm"),
        ("Wafer angle", _angle(geometry["wafer_angle_deg"]), "deg"),
        ("Mirror-center pitch", _length(geometry["mirror_center_pitch_mm"]), "mm"),
        ("T-tip/L-tip plane separation", _length(geometry["mirror_tip_plane_separation_mm"]), "mm"),
    ]
    derived_rows = [
        ("Mirror height", _length(geometry["mirror_height_mm"]), "mm"),
        ("Stack center span", _length(geometry["stack_center_span_mm"]), "mm"),
        ("Mirror-normal spacing", _length(geometry["mirror_normal_spacing_mm"]), "mm"),
        ("Same-tip adjacent distance", _length(geometry["same_tip_distance_mm"]), "mm"),
        ("Opposing-tip distance", _length(geometry["opposing_tip_distance_mm"]), "mm"),
        ("Opposing-tip angle from chassis", _angle(geometry["opposing_tip_to_chassis_deg"]), "deg"),
        ("Mirror-normal angle from chassis", _angle(geometry["mirror_normal_to_chassis_deg"]), "deg"),
        ("Pitch calculated from wafer", _length(geometry["pitch_from_wafer_mm"]), "mm"),
    ]
    return (
        '<div class="mirror-data-grid">'
        + _geometry_table("Serialized geometry inputs", source_rows)
        + _geometry_table("Calculated drawing dimensions", derived_rows)
        + "</div>"
    )


def _geometry_table(title, rows):
    body = "".join(
        f"<tr><th scope=\"row\">{html.escape(str(name))}</th><td class=\"value\">{html.escape(str(value))}</td><td class=\"unit\">{html.escape(str(unit))}</td></tr>"
        for name, value, unit in rows
    )
    return (
        f'<section class="subtable"><h3>{html.escape(title)}</h3><table><thead><tr>'
        '<th>Property</th><th>Value</th><th>Unit</th></tr></thead>'
        f'<tbody>{body}</tbody></table></section>'
    )


def _centered_pair(geometry):
    centers = [list(point) for point in geometry["drawing"]["centers_uv_mm"][:2]]
    top = [list(point) for point in geometry["drawing"]["top_tips_uv_mm"][:2]]
    low = [list(point) for point in geometry["drawing"]["low_tips_uv_mm"][:2]]
    center_u = (centers[0][0] + centers[1][0]) / 2.0
    center_v = (centers[0][1] + centers[1][1]) / 2.0
    for collection in (centers, top, low):
        for point in collection:
            point[0] -= center_u
            point[1] -= center_v
    return centers, top, low


def _fit_transform(points, width, height, padding_x, padding_y):
    min_u = min(point[0] for point in points)
    max_u = max(point[0] for point in points)
    min_v = min(point[1] for point in points)
    max_v = max(point[1] for point in points)
    span_u = max(max_u - min_u, 1.0e-9)
    span_v = max(max_v - min_v, 1.0e-9)
    scale = min((width - 2.0 * padding_x) / span_u, (height - 2.0 * padding_y) / span_v)
    mid_u = (min_u + max_u) / 2.0
    mid_v = (min_v + max_v) / 2.0

    def transform(point):
        return (
            width / 2.0 + (point[0] - mid_u) * scale,
            height / 2.0 - (point[1] - mid_v) * scale,
        )

    return transform, scale


def _svg_open(prefix, width, height):
    return (
        f'<svg class="mirror-svg" viewBox="0 0 {_number(width)} {_number(height)}" role="img" '
        'aria-label="Dimensioned mirror geometry">'
        f'<defs><marker id="{prefix}-arrow" markerWidth="8" markerHeight="8" '
        'refX="4" refY="4" orient="auto-start-reverse" markerUnits="strokeWidth">'
        '<path d="M 0 0 L 8 4 L 0 8 z"></path></marker></defs>'
    )


def _svg_close():
    return "</svg>"


def _figure(class_name, title, caption, svg):
    return (
        f'<figure class="mirror-figure {html.escape(class_name, quote=True)}"><figcaption><strong>{html.escape(title)}</strong>'
        f'<span>{html.escape(caption)}</span></figcaption>{svg}</figure>'
    )


def _line(start, end, class_name):
    return f'<line class="mg-{html.escape(class_name, quote=True)}" x1="{_number(start[0])}" y1="{_number(start[1])}" x2="{_number(end[0])}" y2="{_number(end[1])}"></line>'


def _polyline(points, class_name):
    coordinates = " ".join(f"{_number(x)},{_number(y)}" for x, y in points)
    return f'<polyline class="mg-{html.escape(class_name, quote=True)}" points="{coordinates}"></polyline>'


def _circle(point, radius, class_name):
    return f'<circle class="mg-{html.escape(class_name, quote=True)}" cx="{_number(point[0])}" cy="{_number(point[1])}" r="{_number(radius)}"></circle>'


def _dimension(prefix, start, end, lines, text_x, text_y, anchor="middle", class_name="dimension"):
    result = (
        f'<line class="mg-{html.escape(class_name, quote=True)}" x1="{_number(start[0])}" y1="{_number(start[1])}" x2="{_number(end[0])}" y2="{_number(end[1])}" '
        f'marker-start="url(#{html.escape(prefix, quote=True)}-arrow)" marker-end="url(#{html.escape(prefix, quote=True)}-arrow)"></line>'
    )
    if lines:
        result += _text(text_x, text_y, lines, anchor, "dimension-label")
    return result


def _extension_lines(first_source, first_end, second_source, second_end):
    return [
        _line(first_source, first_end, "construction extension"),
        _line(second_source, second_end, "construction extension"),
    ]


def _text(x, y, lines, anchor, class_name):
    rendered = []
    for index, line in enumerate(lines):
        dy = "0" if index == 0 else "1.15em"
        rendered.append(
            f'<tspan x="{_number(x)}" dy="{dy}">{html.escape(str(line))}</tspan>'
        )
    return '<text class="mg-{}" x="{}" y="{}" text-anchor="{}">{}</text>'.format(
        html.escape(class_name, quote=True),
        _number(x),
        _number(y),
        html.escape(anchor, quote=True),
        "".join(rendered),
    )


def _label_box(x, y, lines, class_name):
    visible_lines = max(1, len(lines))
    box_width = 270.0
    box_height = 20.0 + 17.0 * visible_lines
    text = _text(x + 12.0, y + 21.0, lines, "start", class_name + "-text")
    return (
        f'<rect class="mg-{html.escape(class_name, quote=True)}" x="{_number(x)}" y="{_number(y)}" width="{_number(box_width)}" height="{_number(box_height)}" rx="4"></rect>{text}'
    )


def _leader_label(start, label_point, lines, class_name):
    elbow = (label_point[0] - 15.0, label_point[1] + 24.0)
    return (
        _polyline([start, elbow, label_point], class_name + "-leader")
        + _text(label_point[0], label_point[1], lines, "middle", class_name)
    )


def _angle_arc(origin, radius, start_deg, end_deg, class_name):
    start_rad = math.radians(start_deg)
    end_rad = math.radians(end_deg)
    start = (
        origin[0] + radius * math.cos(start_rad),
        origin[1] - radius * math.sin(start_rad),
    )
    end = (
        origin[0] + radius * math.cos(end_rad),
        origin[1] - radius * math.sin(end_rad),
    )
    large_arc = 1 if abs(end_deg - start_deg) > 180.0 else 0
    return (
        f'<path class="mg-{html.escape(class_name, quote=True)}" d="M {_number(start[0])} {_number(start[1])} A {_number(radius)} {_number(radius)} 0 {large_arc} 0 {_number(end[0])} {_number(end[1])}"></path>'
    )


def _length(value):
    return f"{float(value):.6f}"


def _angle(value):
    return f"{float(value):.3f}"


def _short(value):
    return f"{float(value):.3f}"


def _number(value):
    return f"{float(value):.3f}".rstrip("0").rstrip(".")
