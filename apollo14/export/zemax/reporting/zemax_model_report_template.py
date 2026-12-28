"""Offline HTML presentation for :mod:`zemax_model_report`.

The template contains no external scripts, fonts, or stylesheets.  It renders
orthographic 2D projections and an interactive 3D view from the compact scene
prepared by ``zemax_model_report.py``.  Numeric tables are rendered in Python
so every value remains readable and searchable even if JavaScript is disabled.
"""

import html
import json

if __package__:
    from .mirror_geometry_template import render_mirror_geometry_tab
    from .system_side_view_template import (
        material_label,
        render_material_key,
        render_system_side_view_tab,
    )
else:
    from mirror_geometry_template import render_mirror_geometry_tab  # type: ignore[no-redef]
    from system_side_view_template import (  # type: ignore[no-redef]
        material_label,
        render_material_key,
        render_system_side_view_tab,
    )

_CATEGORY_ORDER = (
    "chassis",
    "mirrors",
    "apertures",
    "detectors",
    "sources",
    "helpers",
    "other",
)
_IDENTITY_FIELDS = (
    "index",
    "comment",
    "label",
    "material",
    "inside_of",
)
_PLACEMENT_FIELDS = ("position", "tilt_deg")
_FRAME_FIELDS = (
    "zemax_local_axes_world",
    "apollo14_local_axes_world",
    "intended_direction",
    "fov_angles_deg",
)
_NON_GEOMETRY_DATA_FIELDS = {
    "analysis_rays",
    "layout_rays",
    "power",
    "sweep_power",
}


def render_model_description_html(
    report,
    *,
    prescription_href,
    report_json_href,
    polygon_hrefs,
    layout_version,
):
    """Return one self-contained model-description HTML document."""
    scene_json = json.dumps(report["scene"], separators=(",", ":"), allow_nan=False)
    # A prescription string must never be able to terminate the script block.
    scene_json = scene_json.replace("<", "\\u003c").replace(">", "\\u003e")
    title = html.escape(report["title"])
    object_count = report["summary"]["object_count"]
    polygon_count = len(report["polygon_geometry"])
    category_controls = _render_category_controls(report)
    warnings = _render_warnings(report.get("warnings", []))
    model_tables = _render_model_tables(report, polygon_hrefs)
    summary_badges = _render_summary_badges(report)
    mirror_tab, mirror_panel = render_mirror_geometry_tab(
        report.get("mirror_geometry"), report.get("chassis_geometry", [])
    )
    side_tab, side_panel = render_system_side_view_tab(report.get("system_side_view"))

    replacements = {
        "__LAYOUT_VERSION__": html.escape(str(layout_version), quote=True),
        "__TITLE__": title,
        "__OBJECT_COUNT__": str(object_count),
        "__POLYGON_COUNT__": str(polygon_count),
        "__SUMMARY_BADGES__": summary_badges,
        "__CATEGORY_CONTROLS__": category_controls,
        "__SCENE_MATERIALS__": _render_scene_materials(report),
        "__MIRROR_TAB__": mirror_tab,
        "__MIRROR_PANEL__": mirror_panel,
        "__SYSTEM_SIDE_TAB__": side_tab,
        "__SYSTEM_SIDE_PANEL__": side_panel,
        "__WARNINGS__": warnings,
        "__MODEL_TABLES__": model_tables,
        "__SCENE_JSON__": scene_json,
        "__PRESCRIPTION_HREF__": html.escape(prescription_href, quote=True),
        "__REPORT_JSON_HREF__": html.escape(report_json_href, quote=True),
    }
    page = _PAGE_TEMPLATE
    for marker, replacement in replacements.items():
        page = page.replace(marker, replacement)
    return page


def _render_scene_materials(report):
    groups = {}
    for item in report["scene"]["objects"]:
        key = (item["category"], material_label(item))
        groups[key] = groups.get(key, 0) + 1
    labels = report["category_labels"]
    return render_material_key([
        (f"{labels.get(category, category)} ({count})", {"material": material})
        for (category, material), count in groups.items()
    ])


def _render_summary_badges(report):
    counts = report["summary"].get("category_counts", {})
    labels = report.get("category_labels", {})
    badges = []
    for category in _CATEGORY_ORDER:
        count = counts.get(category, 0)
        if not count:
            continue
        badges.append(
            f'<span class="summary-badge"><strong>{count}</strong> {html.escape(labels.get(category, category))}</span>'
        )
    return "".join(badges)


def _render_category_controls(report):
    scene = report["scene"]
    present = {item["category"] for item in scene.get("objects", [])}
    labels = report.get("category_labels", {})
    colors = scene.get("category_colors", {})
    controls = []
    for category in _CATEGORY_ORDER:
        if category not in present:
            continue
        controls.append(
            '<label class="check-control">'
            '<input type="checkbox" data-scene-category="{}" checked> '
            '<span class="swatch" style="--swatch:{}"></span>{}'
            "</label>".format(
                html.escape(category, quote=True),
                html.escape(colors.get(category, "#59636e"), quote=True),
                html.escape(labels.get(category, category)),
            )
        )
    return "".join(controls)


def _render_warnings(warnings):
    if not warnings:
        return ""
    items = "".join(f"<li>{html.escape(str(warning))}</li>" for warning in warnings)
    return (
        '<aside class="warning"><strong>Incomplete drawing input</strong>'
        f"<ul>{items}</ul></aside>"
    )


def _render_model_tables(report, polygon_hrefs):
    prescription = report["prescription"]
    lens_unit = prescription.get("units", {}).get("lens", "mm")
    general_sections = [
        _render_value_section(
            "Coordinate units", {"length": lens_unit}, "units"
        )
    ]
    general = '<div class="subtable-grid">{}</div>'.format("".join(general_sections))

    categories = report["object_categories"]
    grouped = {category: [] for category in _CATEGORY_ORDER}
    for sequence_number, optical_object in enumerate(
        prescription.get("objects", []), start=1
    ):
        index = optical_object.get("index", sequence_number)
        category = categories.get(str(index), "other")
        grouped.setdefault(category, []).append(optical_object)

    category_sections = []
    labels = report.get("category_labels", {})
    for category in _CATEGORY_ORDER:
        objects = grouped.get(category, [])
        if not objects:
            continue
        cards = "".join(
            _render_object_card(
                optical_object,
                report.get("polygon_geometry", {}),
                polygon_hrefs,
            )
            for optical_object in objects
        )
        category_sections.append(
            '<details class="object-group" open>'
            '<summary><span>{}</span><small>{} object{}</small></summary>'
            '<div class="object-list">{}</div></details>'.format(
                html.escape(labels.get(category, category)),
                len(objects),
                "" if len(objects) == 1 else "s",
                cards,
            )
        )
    return general + "".join(category_sections)


def _render_object_card(optical_object, polygon_geometry, polygon_hrefs):
    index = optical_object.get("index", "?")
    name = (
        optical_object.get("label")
        or optical_object.get("comment")
        or f"object_{index}"
    )
    sections = []
    sections.append(
        _render_selected_fields(
            "Identity and hierarchy", optical_object, _IDENTITY_FIELDS
        )
    )
    sections.append(
        _render_selected_fields("Placement", optical_object, _PLACEMENT_FIELDS)
    )
    if "data" in optical_object:
        geometry_data = {
            key: value
            for key, value in optical_object["data"].items()
            if key not in _NON_GEOMETRY_DATA_FIELDS
        }
        if geometry_data:
            sections.append(
                _render_value_section("Geometry", geometry_data, "geometry")
            )
    frame_values = {
        key: optical_object[key] for key in _FRAME_FIELDS if key in optical_object
    }
    if frame_values:
        sections.append(_render_value_section("Frames and directions", frame_values, ""))

    polygon_file = optical_object.get("data", {}).get("polygon_file")
    if polygon_file and polygon_file in polygon_geometry:
        sections.append(
            _render_polygon_sections(
                polygon_geometry[polygon_file], polygon_hrefs.get(polygon_file)
            )
        )

    search_text = " ".join(
        str(value)
        for value in (index, name, optical_object.get("material", ""))
    ).casefold()
    return (
        '<details class="object-card" data-object-search="{}">'
        '<summary><strong>Object {} · {}</strong></summary>'
        '<div class="subtable-grid">{}</div></details>'
    ).format(
        html.escape(search_text, quote=True),
        html.escape(str(index)),
        html.escape(str(name)),
        "".join(section for section in sections if section),
    )


def _render_selected_fields(title, mapping, fields):
    selected = {key: mapping[key] for key in fields if key in mapping}
    return _render_value_section(title, selected, "")


def _render_value_section(title, value, prefix):
    rows = list(_flatten_rows(value, prefix))
    if not rows:
        return ""
    body = "".join(
        f"<tr><th scope=\"row\">{html.escape(_display_property(path))}</th><td class=\"value\">{html.escape(_display_value(item))}</td>"
        f"<td class=\"unit\">{html.escape(_unit_for_path(path))}</td></tr>"
        for path, item in rows
    )
    return (
        f'<section class="subtable"><h4>{html.escape(title)}</h4><table>'
        '<thead><tr><th>Property</th><th>Value</th><th>Unit</th></tr></thead>'
        f"<tbody>{body}</tbody></table></section>"
    )


def _flatten_rows(value, prefix):
    if isinstance(value, dict):
        if not value:
            yield prefix or "value", "{}"
            return
        for key, item in value.items():
            child = f"{prefix}.{key}" if prefix else str(key)
            yield from _flatten_rows(item, child)
        return
    if isinstance(value, list):
        if not value:
            yield prefix or "value", "[]"
            return
        labels = _sequence_labels(prefix, len(value))
        for index, item in enumerate(value):
            label = labels[index]
            child = f"{prefix}.{label}" if prefix else label
            yield from _flatten_rows(item, child)
        return
    yield prefix or "value", value


def _sequence_labels(prefix, length):
    final_name = prefix.rsplit(".", 1)[-1].casefold()
    vector_names = {
        "position",
        "tilt_deg",
        "intended_direction",
        "x",
        "y",
        "z",
    }
    if length == 3 and (
        final_name in vector_names
        or final_name.endswith("_axis_world")
        or final_name in {"minimum", "maximum"}
    ):
        return ("x", "y", "z")
    if length == 2 and final_name == "fov_angles_deg":
        return ("x", "y")
    return tuple(f"[{index}]" for index in range(1, length + 1))


def _display_property(path):
    return path.replace(".[", "[").replace("_", " ")


def _display_value(value):
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float):
        return format(value, ".12g")
    return str(value)


def _unit_for_path(path):
    name = path.casefold()
    if "wavelength" in name and (name.endswith("_um") or "wavelengths_um" in name):
        return "µm"
    if "thickness_nm" in name:
        return "nm"
    if (
        "position" in name
        or "half_width" in name
        or name.endswith("width_mm")
        or name.endswith("height_mm")
        or name.endswith("length_mm")
        or name.endswith("z_length")
    ):
        return "mm"
    if "tilt" in name or "angle" in name or "fov" in name:
        return "deg"
    return ""


def _render_polygon_sections(polygon, polygon_href):
    if polygon.get("error"):
        return (
            '<section class="subtable"><h4>Polygon geometry</h4>'
            '<p class="empty">{}</p></section>'.format(
                html.escape(polygon["error"])
            )
        )
    vertex_rows = "".join(
        "<tr><th scope=\"row\">{}</th><td>{}</td><td>{}</td><td>{}</td></tr>".format(
            vertex_number,
            *[html.escape(_display_value(value)) for value in vertex],
        )
        for vertex_number, vertex in enumerate(
            polygon.get("vertices_local_mm", []), start=1
        )
    )
    facet_rows = "".join(
        "<tr><th scope=\"row\">{}</th><td>{}</td><td>{}</td></tr>".format(
            facet_number,
            html.escape(", ".join(str(value) for value in facet["vertex_numbers"])),
            html.escape(str(facet["face_number"])),
        )
        for facet_number, facet in enumerate(polygon.get("facets", []), start=1)
    )
    file_line = html.escape(polygon["file_name"])
    if polygon_href:
        file_line = f'<a href="{html.escape(polygon_href, quote=True)}" target="_blank" rel="noopener">{file_line}</a>'
    return "".join(
        [
            '<section class="subtable wide"><h4>Polygon file vertices</h4>',
            '<p class="file-fact">{} · SHA-256 <code>{}</code></p>'.format(
                file_line, html.escape(polygon.get("sha256", "unavailable"))
            ),
            '<table><thead><tr><th>Vertex</th><th>Local X</th><th>Local Y</th>'
            f'<th>Local Z</th></tr></thead><tbody>{vertex_rows}</tbody></table></section>',
            '<section class="subtable wide"><h4>Polygon file facets</h4>',
            '<table><thead><tr><th>Facet</th><th>Vertex numbers</th>'
            '<th>Face number</th></tr></thead>'
            f'<tbody>{facet_rows}</tbody></table></section>',
        ]
    )


_PAGE_TEMPLATE = r'''<!doctype html>
<html lang="en" data-apollo14-report-layout="__LAYOUT_VERSION__">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Cache-Control" content="no-store, no-cache, must-revalidate">
<meta http-equiv="Pragma" content="no-cache">
<meta http-equiv="Expires" content="0">
<title>__TITLE__</title>
<style>
:root { color-scheme:light; font-family:Inter,"Segoe UI",system-ui,sans-serif;
  background:#fff; color:#202122; --border:#c8ccd1; --muted:#54595d;
  --link:#3366cc; --panel:#f8f9fa; --accent:#2f6f9f; }
* { box-sizing:border-box; }
body { margin:0; background:#fff; }
header, main { width:min(1780px,100%); margin:auto; padding:22px; }
header { border-bottom:1px solid var(--border); }
h1,h2,h3 { font-family:Georgia,serif; font-weight:500; }
h1 { margin:.2rem 0 .45rem; font-size:clamp(1.8rem,3vw,2.55rem); }
h2 { margin:0 0 12px; font-size:1.45rem; }
h3 { margin:0; font-size:1.18rem; }
h4 { margin:0 0 9px; font-size:.92rem; }
p { line-height:1.48; }
a { color:var(--link); }
code { overflow-wrap:anywhere; padding:1px 4px; background:#eaecf0; border-radius:2px;
  font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:.82em; }
.tag { display:inline-block; padding:4px 9px; border:1px solid #a2a9b1;
  border-radius:999px; color:var(--muted); font-size:.8rem; }
.lede { max-width:1000px; margin:.45rem 0; color:var(--muted); }
.summary-badges,.header-links,.scene-controls { display:flex; flex-wrap:wrap; gap:8px 13px; }
.summary-badges { margin:14px 0 0; }
.summary-badge { padding:5px 9px; border-radius:3px; background:#eaecf0; font-size:.8rem; }
.header-links { margin-top:13px; font-size:.87rem; }
.report-tabs { display:flex; flex-wrap:wrap; gap:5px; margin:0 0 18px;
  padding:5px; border:1px solid var(--border); border-radius:6px; background:#eaecf0; }
.report-tab { padding:9px 15px; border-color:transparent; background:transparent; cursor:pointer;
  color:#3a3f44; font-weight:600; }
.report-tab:hover { background:#f8f9fa; }
.report-tab:focus-visible { outline:3px solid rgba(51,102,204,.35); outline-offset:1px; }
.report-tab[aria-selected="true"] { border-color:var(--border); background:#fff; color:#202122;
  box-shadow:0 1px 2px rgba(0,0,0,.08); }
.tab-panel[hidden] { display:none; }
.panel { border:1px solid var(--border); border-radius:5px; background:#fff; }
.scene-options { margin-bottom:18px; padding:13px 15px; background:var(--panel); }
.scene-options strong { margin-right:4px; }
.check-control { display:inline-flex; align-items:center; gap:5px; font-size:.84rem; cursor:pointer; }
.check-control input { margin:0; }
.swatch { width:11px; height:11px; border-radius:2px; background:var(--swatch); }
.drawings { display:grid; grid-template-columns:repeat(2,minmax(420px,1fr)); gap:18px; }
.drawing-panel { min-width:0; overflow:hidden; }
.drawing-header { display:flex; align-items:center; justify-content:space-between; gap:12px;
  padding:13px 15px; border-bottom:1px solid var(--border); background:var(--panel); }
.drawing-header label { color:var(--muted); font-size:.82rem; }
.drawing-actions { display:flex; flex-wrap:wrap; align-items:center; justify-content:flex-end; gap:9px; }
select,button,input[type="search"] { font:inherit; }
select,button { padding:5px 8px; border:1px solid #a2a9b1; border-radius:3px; background:#fff; }
.canvas-wrap { position:relative; width:100%; height:520px; background:#fff; }
canvas { display:block; width:100%; height:100%; touch-action:none; }
#view2d,#view3d { cursor:grab; }
#view2d.dragging,#view3d.dragging { cursor:grabbing; }
.drawing-note { margin:0; padding:9px 14px 12px; color:var(--muted); font-size:.78rem; }
.numeric { margin-top:28px; }
.numeric-intro { color:var(--muted); max-width:1050px; }
.mirror-geometry { min-width:0; }
.mirror-intro { display:flex; align-items:flex-start; justify-content:space-between; gap:24px;
  margin-bottom:18px; }
.mirror-intro p { max-width:1040px; margin:.35rem 0 0; color:var(--muted); }
.line-key { display:grid; flex:0 0 auto; gap:7px; padding:11px 13px;
  border:1px solid var(--border); border-radius:5px; background:var(--panel); font-size:.78rem; }
.line-key span { display:flex; align-items:center; gap:8px; white-space:nowrap; }
.line-sample { width:35px; height:0; border-top:3px solid #d78b00; }
.line-sample.dimension { border-top:2px dashed #315b8a; }
.line-sample.construction { border-top:2px dotted #526171; }
.mirror-plot-grid { display:grid; grid-template-columns:minmax(280px,.72fr) minmax(420px,1.28fr) minmax(360px,1fr);
  gap:16px; align-items:stretch; }
.mirror-figure { min-width:0; margin:0; border:1px solid var(--border); border-radius:5px;
  background:#fff; overflow:hidden; }
.mirror-figure figcaption { display:flex; flex-direction:column; gap:3px; min-height:62px;
  padding:10px 13px; border-bottom:1px solid var(--border); background:var(--panel); }
.mirror-figure figcaption strong { font-family:Georgia,serif; font-size:1rem; font-weight:500; }
.mirror-figure figcaption span { color:var(--muted); font-size:.75rem; }
.mirror-figure.full-stack { grid-row:span 2; }
.mirror-figure.angle-detail { grid-column:2; }
.mirror-figure.face-detail { grid-column:3; }
.mirror-svg { display:block; width:100%; height:auto; background:#fff; }
.mirror-svg line,.mirror-svg path,.mirror-svg polyline { vector-effect:non-scaling-stroke; }
.mirror-svg marker path { fill:#315b8a; }
.mg-physical { fill:none; stroke:#d78b00; stroke-width:3.8; stroke-linecap:round; }
.mg-physical.thick { stroke-width:6; }
.mg-construction { fill:none; stroke:#526171; stroke-width:1.15; stroke-dasharray:2 5; }
.mg-construction.plane { stroke-width:1.45; }
.mg-construction.extension { stroke:#7d8994; stroke-width:.85; }
.mg-dimension,.mg-opposing,.mg-normal-spacing,.mg-normal-vector { fill:none; stroke:#315b8a;
  stroke-width:1.55; stroke-dasharray:7 5; }
.mg-opposing { stroke:#b21f61; stroke-width:2; }
.mg-normal-spacing,.mg-normal-vector { stroke:#238443; stroke-width:2; }
.mg-center-point { fill:#26364a; }
.mg-opposing-point { fill:#b21f61; }
.mg-mirror-angle,.mg-normal-angle { fill:none; stroke:#a56700; stroke-width:1.5; stroke-dasharray:6 4; }
.mg-normal-angle { stroke:#238443; }
.mirror-svg text { font-family:Inter,"Segoe UI",system-ui,sans-serif; font-size:12px; fill:#26364a; }
.mirror-svg .mg-mirror-label { fill:#6f4300; font-weight:600; }
.mirror-svg .mg-plane-label { fill:#526171; font-size:11px; }
.mirror-svg .mg-dimension-label { fill:#294f76; font-size:11px; font-weight:600; paint-order:stroke;
  stroke:#fff; stroke-width:4px; stroke-linejoin:round; }
.mirror-svg .mg-opposing-label { fill:#8f174d; font-weight:600; }
.mirror-svg .mg-angle-label { fill:#6552a3; font-size:11px; font-weight:600; }
.mirror-svg .mg-formula-label { fill:#315b8a; font-size:11px; }
.mg-opposing-box { fill:#fff; stroke:#d892b3; }
.mg-note-box,.mg-angle-box { fill:#fff8e7; stroke:#d9b45f; }
.mirror-svg .mg-opposing-box-text { fill:#8f174d; font-size:11px; font-weight:600; }
.mirror-svg .mg-note-box-text,.mirror-svg .mg-angle-box-text { fill:#4d4330; font-size:11px; }
.mg-normal-label-leader { fill:none; stroke:#238443; stroke-width:1.1; stroke-dasharray:5 4; }
.mirror-svg .mg-normal-label { fill:#176b34; font-size:11px; font-weight:600;
  paint-order:stroke; stroke:#fff; stroke-width:4px; }
.mirror-face { fill:#f7be55; stroke:#8b5600; stroke-width:2; }
.chassis-geometry { margin-top:28px; }
.chassis-geometry>p { max-width:1040px; color:var(--muted); }
.chassis-plot-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:16px; }
.chassis-plot-grid .mirror-svg text { font-size:14px; }
.mg-chassis-face { fill:#e2ebf3; stroke:#4f7294; stroke-width:2; }
.mg-physical.chassis { stroke:#4f7294; stroke-width:2; }
.system-side-view>p { max-width:1150px; color:var(--muted); }
.system-side-layout { display:grid; grid-template-columns:minmax(0,1.2fr) minmax(0,1fr); gap:16px; align-items:start; }
.system-side-details { display:grid; gap:16px; min-width:0; }
.chassis-angle-detail { margin-top:16px; }
.chassis-angle-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); }
.mirror-tip-detail { margin-top:16px; }
.mirror-tip-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); }
.mirror-tip-summary { min-width:0; }
.mirror-tip-summary .subtable,.mirror-tip-summary p { margin:14px 18px; }
.mirror-tip-summary p { color:var(--muted); font-size:.88rem; }
.plot-materials { margin:12px 16px; padding:10px 12px; border-left:3px solid #4f7294;
  background:#f8fafc; font-size:.82rem; line-height:1.5; overflow-wrap:anywhere; }
.plot-materials dl { margin:4px 0 0; }
.plot-materials dl>div { display:flex; flex-wrap:wrap; gap:2px 12px; }
.plot-materials dt { color:var(--muted); }
.plot-materials dd { margin:0; font-weight:600; }
.plot-materials p,.mirror-tip-summary .plot-materials p { margin:7px 0 0; font-size:inherit; }
.mg-tip-boundary { fill:#e4f6f1; fill-opacity:.65; stroke:#087f79; stroke-width:2; stroke-dasharray:9 4; }
.mg-tip-point { fill:#a06400; stroke:#fff; stroke-width:1; }
.mg-projector-datum { fill:none; stroke:#7254b3; stroke-width:2; stroke-dasharray:7 4; }
.mg-far-datum { fill:none; stroke:#9b4c1b; stroke-width:2; stroke-dasharray:7 4; }
.system-svg-scroll,.system-detail-scroll { overflow-x:auto; }
.system-svg-scroll svg { min-width:680px; }
.system-detail-scroll svg { min-width:560px; }
.system-side-view .mirror-svg text { font-size:15px; }
.system-side-view .mg-plane-label { font-size:13px; }
.mg-projector { stroke:#7254b3; stroke-width:5; }
.mg-projector-axis { stroke:#7254b3; stroke-width:2; stroke-dasharray:7 4; }
.mg-pupil { stroke:#23856f; stroke-width:5; }
.mg-aperture-frame { stroke:#c84c5a; stroke-width:6; }
.mg-aperture-opening { stroke:#c84c5a; stroke-width:1.5; stroke-dasharray:3 5; }
.mg-axis { stroke:#315b8a; stroke-width:1.5; }
.mg-panto-angle { fill:none; stroke:#315b8a; stroke-width:2; }
.mg-projector-angle { fill:none; stroke:#7254b3; stroke-width:2; }
.mg-end-face { stroke:#9b4c1b; stroke-width:3; }
.mg-end-angle { fill:none; stroke:#9b4c1b; stroke-width:2; }
.mg-angle-leader { fill:none; stroke:#647383; stroke-width:1; }
.system-side-view .mg-line-label { font-size:14px; font-weight:600; paint-order:stroke; stroke:#fff; stroke-width:4px; }
.system-side-view .mg-angle-symbol { font-size:19px; font-weight:700; paint-order:stroke; stroke:#fff; stroke-width:4px; }
.system-side-view .mg-projector-label { fill:#7254b3; font-weight:600; }
.system-side-view .mg-pupil-label { fill:#23856f; font-weight:600; }
.system-side-view .mg-aperture-label { fill:#a33844; font-weight:600; }
.system-side-tables .subtable { margin-top:16px; }
.system-side-tables p { color:var(--muted); }
.mirror-data-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; margin-top:18px; }
.mirror-data-grid .subtable { margin:0; }
.mirror-data-grid h3 { margin-bottom:10px; }
.table-tools { display:flex; flex-wrap:wrap; align-items:center; gap:8px; margin:14px 0; }
.table-tools input { min-width:260px; padding:7px 9px; border:1px solid #a2a9b1; border-radius:3px; }
.subtable-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:13px; margin:13px 0; }
.subtable { min-width:0; padding:12px; border:1px solid var(--border); border-radius:4px; overflow:auto; }
.subtable.wide { grid-column:1/-1; }
table { width:100%; border-collapse:collapse; font-variant-numeric:tabular-nums; font-size:.82rem; }
th,td { padding:6px 8px; border:1px solid var(--border); text-align:left; vertical-align:top; }
thead th { background:#eaecf0; font-weight:600; }
tbody th { width:45%; background:#f8f9fa; font-weight:500; overflow-wrap:anywhere; }
td.value { text-align:right; overflow-wrap:anywhere; }
td.unit { width:3.7rem; color:var(--muted); white-space:nowrap; }
.object-group { margin:15px 0; border:1px solid var(--border); border-radius:5px; }
.object-group>summary { display:flex; justify-content:space-between; gap:12px; padding:12px 14px;
  background:#eaecf0; cursor:pointer; font-family:Georgia,serif; font-size:1.05rem; }
.object-group>summary small { color:var(--muted); font-family:Inter,"Segoe UI",sans-serif; font-size:.76rem; }
.object-list { padding:12px; }
.object-card { margin:8px 0; border:1px solid var(--border); border-radius:4px; }
.object-card>summary { display:flex; justify-content:space-between; gap:12px; padding:10px 12px;
  cursor:pointer; background:#f8f9fa; }
.object-card>summary span { color:var(--muted); font-size:.8rem; }
.object-card>.subtable-grid { padding:0 12px 12px; }
.object-card.filtered { display:none; }
.file-fact,.empty { color:var(--muted); font-size:.8rem; }
.warning { margin:14px 0; padding:12px 15px; border-left:4px solid #b32424; background:#fee7e6; }
.warning ul { margin:7px 0 0; }
@media(max-width:1250px) { .mirror-plot-grid { grid-template-columns:minmax(280px,.8fr) minmax(420px,1.2fr); }
  .mirror-figure.spacing-detail,.mirror-figure.face-detail { grid-column:auto; }
  .mirror-figure.angle-detail { grid-column:2; } }
@media(max-width:1000px) { .drawings { grid-template-columns:1fr; }
  .system-side-layout { grid-template-columns:minmax(0,1fr); }
  .chassis-angle-grid { grid-template-columns:minmax(0,1fr); }
  .mirror-tip-grid { grid-template-columns:minmax(0,1fr); }
  .chassis-plot-grid { grid-template-columns:1fr; }
  .mirror-intro { flex-direction:column; } .mirror-plot-grid { grid-template-columns:1fr 1fr; }
  .mirror-figure.full-stack { grid-row:span 2; } .mirror-figure.angle-detail { grid-column:auto; }
  .mirror-data-grid { grid-template-columns:1fr; } }
@media(max-width:700px) { header,main { padding:14px; } .drawings { grid-template-columns:minmax(0,1fr); }
  .canvas-wrap { height:420px; } .subtable-grid { grid-template-columns:1fr; }
  .subtable.wide { grid-column:auto; } .drawing-header { align-items:flex-start; flex-direction:column; }
  .table-tools input { min-width:100%; } .mirror-plot-grid { grid-template-columns:1fr; }
  .mirror-figure.full-stack { grid-row:auto; } .line-key { width:100%; }
  .report-tab { flex:1 1 auto; } }
</style>
</head>
<body>
<header>
  <span class="tag">Geometry used by the generated OpticStudio model</span>
  <h1>__TITLE__</h1>
  <p class="lede">The drawings and numeric tables come from the same exported
  <code>prescription.json</code> used by the ZOS-API builder. The model contains
  __OBJECT_COUNT__ non-sequential objects and __POLYGON_COUNT__ referenced polygon file(s).
  Coordinates use the Zemax global XYZ frame.</p>
  <div class="summary-badges">__SUMMARY_BADGES__</div>
  <div class="header-links">
    <a href="#numeric-data">Numeric input tables</a>
    <a href="__PRESCRIPTION_HREF__" target="_blank" rel="noopener">Open source prescription JSON</a>
    <a href="__REPORT_JSON_HREF__" target="_blank" rel="noopener">Open model report JSON</a>
  </div>
</header>
<main>
  <nav class="report-tabs" role="tablist" aria-label="Model report sections">
    <button id="tab-model-drawings" class="report-tab" type="button" role="tab"
      aria-selected="true" aria-controls="model-drawings">Model drawings</button>
    __SYSTEM_SIDE_TAB__
    __MIRROR_TAB__
    <button id="tab-numeric-data" class="report-tab" type="button" role="tab"
      aria-selected="false" aria-controls="numeric-data" tabindex="-1">Numeric model data</button>
  </nav>
  <section id="model-drawings" class="tab-panel" role="tabpanel" aria-labelledby="tab-model-drawings">
    <section class="scene-options panel" aria-label="Drawing visibility">
      <div class="scene-controls"><strong>Show</strong>__CATEGORY_CONTROLS__
        <label class="check-control"><input id="show-directions" type="checkbox" checked> Projector directions</label>
        <label class="check-control"><input id="show-labels" type="checkbox"> Object / material labels</label>
      </div>
    </section>
    <section class="drawings" aria-label="Model drawings">
      <article class="drawing-panel panel">
        <div class="drawing-header"><h2>2D drawing</h2>
          <div class="drawing-actions">
            <label class="check-control"><input id="show-dimensions" type="checkbox"> Dimension labels</label>
            <label>Projection
              <select id="projection"><option value="xy">XY</option><option value="xz">XZ</option>
                <option value="yz" selected>YZ</option></select>
            </label>
            <button id="reset-2d-view" type="button">Reset view</button>
          </div>
        </div>
        <div class="canvas-wrap"><canvas id="view2d" aria-label="Orthographic model projection"></canvas></div>
        __SCENE_MATERIALS__
        <p class="drawing-note">Drag to pan, use the mouse wheel to zoom, and double-click to reset. The equal-scale grid updates with the visible range; values are millimetres in the Zemax global frame.</p>
      </article>
      <article class="drawing-panel panel">
        <div class="drawing-header"><h2>3D drawing</h2>
          <div class="drawing-actions">
            <label>Drag
              <select id="view3d-drag-mode"><option value="rotate">Rotate</option><option value="pan">Pan</option></select>
            </label>
            <button id="reset-view" type="button">Reset view</button>
          </div>
        </div>
        <div class="canvas-wrap"><canvas id="view3d" aria-label="Interactive three-dimensional model view"></canvas></div>
        __SCENE_MATERIALS__
        <p class="drawing-note">Choose Rotate or Pan, then drag. Shift-drag and middle/right drag pan directly. Use the mouse wheel to zoom and double-click to reset. Direction-arrow length is a display scale; its direction is the stored unit vector.</p>
      </article>
    </section>
  </section>
  __SYSTEM_SIDE_PANEL__
  __MIRROR_PANEL__
  <section class="numeric tab-panel" id="numeric-data" role="tabpanel" aria-labelledby="tab-numeric-data">
    <h2>Numeric model data</h2>
    <p class="numeric-intro">Geometric inputs are divided by object role, placement,
    dimensions, and coordinate frames. Polygon vertices are shown in
    their object-local frame; the object position and tilt place them in the global frame.</p>
    __WARNINGS__
    <div class="table-tools">
      <input id="object-search" type="search" placeholder="Filter objects by number, name, or material" aria-label="Filter object tables">
      <button id="expand-objects" type="button">Expand visible objects</button>
      <button id="collapse-objects" type="button">Collapse objects</button>
    </div>
    __MODEL_TABLES__
  </section>
</main>
<script id="scene-data" type="application/json">__SCENE_JSON__</script>
<script>
"use strict";
const scene = JSON.parse(document.getElementById("scene-data").textContent);
const canvas2d = document.getElementById("view2d");
const canvas3d = document.getElementById("view3d");
const projectionSelect = document.getElementById("projection");
const dragMode3d = document.getElementById("view3d-drag-mode");
const labelsToggle = document.getElementById("show-labels");
const dimensionsToggle = document.getElementById("show-dimensions");
const directionsToggle = document.getElementById("show-directions");
const categoryInputs = Array.from(document.querySelectorAll("[data-scene-category]"));
const state2d = { zoom: 1, panX: 0, panY: 0, dragging: false, x: 0, y: 0 };
const state3d = { yaw: -0.78, pitch: 0.48, zoom: 1, panX: 0, panY: 0, dragging: false, dragMode: "rotate", x: 0, y: 0 };
const tabButtons = Array.from(document.querySelectorAll('[role="tab"][aria-controls]'));
const tabPanels = Array.from(document.querySelectorAll('.tab-panel[role="tabpanel"]'));

function activateTab(panelId, updateHash=false) {
  const selectedButton = tabButtons.find(button => button.getAttribute("aria-controls") === panelId);
  const selectedPanel = tabPanels.find(panel => panel.id === panelId);
  if (!selectedButton || !selectedPanel) return;
  tabButtons.forEach(button => {
    const selected = button === selectedButton;
    button.setAttribute("aria-selected", selected ? "true" : "false");
    button.tabIndex = selected ? 0 : -1;
  });
  tabPanels.forEach(panel => { panel.hidden = panel !== selectedPanel; });
  if (updateHash) history.replaceState(null, "", `#${panelId}`);
  if (panelId === "model-drawings") requestAnimationFrame(redraw);
}

tabButtons.forEach((button, index) => {
  button.addEventListener("click", () => activateTab(button.getAttribute("aria-controls"), true));
  button.addEventListener("keydown", event => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    event.preventDefault();
    const direction = event.key === "ArrowRight" ? 1 : -1;
    const next = tabButtons[(index + direction + tabButtons.length) % tabButtons.length];
    activateTab(next.getAttribute("aria-controls"), true);
    next.focus();
  });
});
document.querySelectorAll('a[href^="#"]').forEach(link => {
  link.addEventListener("click", event => {
    const panelId = link.getAttribute("href").slice(1);
    if (!tabPanels.some(panel => panel.id === panelId)) return;
    event.preventDefault();
    activateTab(panelId, true);
    document.getElementById(panelId).scrollIntoView({block:"start"});
  });
});

function prepareCanvas(canvas) {
  const ratio = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const width = Math.max(1, Math.round(rect.width * ratio));
  const height = Math.max(1, Math.round(rect.height * ratio));
  if (canvas.width !== width || canvas.height !== height) { canvas.width = width; canvas.height = height; }
  const context = canvas.getContext("2d");
  context.setTransform(ratio, 0, 0, ratio, 0, 0);
  context.clearRect(0, 0, rect.width, rect.height);
  return { context, width: rect.width, height: rect.height };
}

function visibleCategories() {
  return new Set(categoryInputs.filter(input => input.checked).map(input => input.dataset.sceneCategory));
}
function visibleObjects() {
  const categories = visibleCategories();
  return scene.objects.filter(object => categories.has(object.category));
}
function vectorEnd(vector) {
  return vector.origin.map((value, axis) => value + vector.direction[axis] * scene.direction_arrow_length_mm);
}
function allWorldPoints(objects) {
  const points = [];
  objects.forEach(object => {
    object.points.forEach(point => points.push(point));
    if (directionsToggle.checked) object.vectors.forEach(vector => { points.push(vector.origin); points.push(vectorEnd(vector)); });
  });
  return points.length ? points : [[-1,-1,-1],[1,1,1]];
}
function hexAlpha(hex, alpha) {
  const normalized = hex.replace("#", "");
  const value = parseInt(normalized.length === 3 ? normalized.split("").map(v => v + v).join("") : normalized, 16);
  return `rgba(${(value >> 16) & 255},${(value >> 8) & 255},${value & 255},${alpha})`;
}
function niceStep(span, target=8) {
  if (!(span > 0)) return 1;
  const rough = span / target;
  const exponent = Math.pow(10, Math.floor(Math.log10(rough)));
  return [1,2,2.5,5,10].map(v => v * exponent).reduce((best, value) =>
    Math.abs(value - rough) < Math.abs(best - rough) ? value : best);
}
function formatTick(value) {
  if (Math.abs(value) < 1e-10) return "0";
  return Number(value.toPrecision(5)).toString();
}
function fitProjection(points, projector, width, height, padding, view=null) {
  const projected = points.map(projector);
  const xs = projected.map(point => point[0]);
  const ys = projected.map(point => point[1]);
  let minX = Math.min(...xs), maxX = Math.max(...xs), minY = Math.min(...ys), maxY = Math.max(...ys);
  if (maxX === minX) { minX -= .5; maxX += .5; }
  if (maxY === minY) { minY -= .5; maxY += .5; }
  const baseScale = Math.min((width - 2 * padding) / (maxX - minX), (height - 2 * padding) / (maxY - minY));
  const midX = (minX + maxX) / 2, midY = (minY + maxY) / 2;
  const fit = {
    scale: baseScale * (view ? view.zoom : 1),
    panX: view ? view.panX : 0,
    panY: view ? view.panY : 0,
    bounds: { minX, maxX, minY, maxY },
    screen(point) { const p = projector(point); return [width / 2 + fit.panX + (p[0] - midX) * fit.scale, height / 2 + fit.panY - (p[1] - midY) * fit.scale, p[2] || 0]; },
    coordinatesAtScreen(x, y) { return [midX + (x - width / 2 - fit.panX) / fit.scale, midY - (y - height / 2 - fit.panY) / fit.scale]; }
  };
  return fit;
}
function pathPolygon(context, points) {
  if (!points.length) return;
  context.beginPath(); context.moveTo(points[0][0], points[0][1]);
  points.slice(1).forEach(point => context.lineTo(point[0], point[1])); context.closePath();
}
function drawArrow(context, start, end, color, width=1.7) {
  const dx = end[0] - start[0], dy = end[1] - start[1];
  const length = Math.hypot(dx, dy); if (length < 2) return;
  const ux = dx / length, uy = dy / length, size = 8;
  context.save(); context.strokeStyle = color; context.fillStyle = color; context.lineWidth = width;
  context.beginPath(); context.moveTo(start[0], start[1]); context.lineTo(end[0], end[1]); context.stroke();
  context.beginPath(); context.moveTo(end[0], end[1]);
  context.lineTo(end[0] - ux * size - uy * size * .55, end[1] - uy * size + ux * size * .55);
  context.lineTo(end[0] - ux * size + uy * size * .55, end[1] - uy * size - ux * size * .55);
  context.closePath(); context.fill(); context.restore();
}
function drawLabel(context, point, text, color) {
  context.save(); context.font = "12px Segoe UI, sans-serif"; context.textBaseline = "middle";
  const width = context.measureText(text).width; const x = point[0] + 5, y = point[1] - 7;
  context.fillStyle = "rgba(255,255,255,.82)"; context.fillRect(x - 2, y - 8, width + 5, 16);
  context.fillStyle = color; context.fillText(text, x, y); context.restore();
}
function drawGrid2d(context, fit, width, height, labels) {
  const topLeft = fit.coordinatesAtScreen(42, 28), bottomRight = fit.coordinatesAtScreen(width - 18, height - 28);
  const minX = Math.min(topLeft[0], bottomRight[0]), maxX = Math.max(topLeft[0], bottomRight[0]);
  const minY = Math.min(topLeft[1], bottomRight[1]), maxY = Math.max(topLeft[1], bottomRight[1]);
  const targetIntervals = Math.max(4, Math.min(12, Math.round(Math.min(width - 60, height - 56) / 75)));
  const step = niceStep(Math.max(maxX-minX,maxY-minY), targetIntervals);
  context.save(); context.font = "10px Segoe UI, sans-serif"; context.fillStyle = "#72777d";
  for (let value = Math.ceil(minX/step)*step, n=0; value <= maxX+step*1e-8 && n<100; value+=step,n++) {
    const x = fit.screen(labels.point(value,0))[0]; context.strokeStyle = Math.abs(value)<step*1e-8 ? "#a2a9b1" : "#eaecf0";
    context.beginPath(); context.moveTo(x,28); context.lineTo(x,height-28); context.stroke();
    context.textAlign="center"; context.fillText(formatTick(value),x,height-9);
  }
  for (let value = Math.ceil(minY/step)*step, n=0; value <= maxY+step*1e-8 && n<100; value+=step,n++) {
    const y = fit.screen(labels.point(0,value))[1]; context.strokeStyle = Math.abs(value)<step*1e-8 ? "#a2a9b1" : "#eaecf0";
    context.beginPath(); context.moveTo(42,y); context.lineTo(width-18,y); context.stroke();
    context.textAlign="right"; context.fillText(formatTick(value),38,y+3);
  }
  context.fillStyle="#202122"; context.font="600 12px Segoe UI, sans-serif"; context.textAlign="right";
  context.fillText(`${labels.horizontal} (mm)`,width-18,height-9);
  context.save(); context.translate(13,30); context.rotate(-Math.PI/2); context.textAlign="right";
  context.fillText(`${labels.vertical} (mm)`,0,0); context.restore(); context.restore();
}

function formatDimension(value) {
  return Number(value.toPrecision(4)).toString();
}
function drawDimensionLabels2d(context, fit, objects, projection, width, height) {
  const worldPoints = objects.flatMap(object => object.points);
  if (worldPoints.length < 2) return;
  const projected = worldPoints.map(projection.project);
  const horizontal = projected.map(point => point[0]), vertical = projected.map(point => point[1]);
  const minHorizontal = Math.min(...horizontal), maxHorizontal = Math.max(...horizontal);
  const minVertical = Math.min(...vertical), maxVertical = Math.max(...vertical);
  const screenPoints = worldPoints.map(fit.screen);
  const rawLeft = Math.min(...screenPoints.map(point => point[0]));
  const rawRight = Math.max(...screenPoints.map(point => point[0]));
  const rawTop = Math.min(...screenPoints.map(point => point[1]));
  const rawBottom = Math.max(...screenPoints.map(point => point[1]));
  const left = Math.max(48,Math.min(width-18,rawLeft));
  const right = Math.max(48,Math.min(width-18,rawRight));
  const top = Math.max(28,Math.min(height-34,rawTop));
  const bottom = Math.max(28,Math.min(height-34,rawBottom));
  const spanHorizontal = maxHorizontal - minHorizontal, spanVertical = maxVertical - minVertical;
  const color = "#2f6f9f";
  context.save(); context.strokeStyle = color; context.fillStyle = color;
  context.lineWidth = 1; context.font = "600 10px Segoe UI, sans-serif";
  if (spanHorizontal > 1e-9 && right - left > 24) {
    const below = rawBottom + 22 < height - 26;
    const y = Math.max(34,Math.min(height-38,below ? bottom+10 : top-10));
    context.beginPath(); context.moveTo(left,y); context.lineTo(right,y);
    context.moveTo(left,y-4); context.lineTo(left,y+4); context.moveTo(right,y-4); context.lineTo(right,y+4); context.stroke();
    const text = `Δ${projection.horizontal} ${formatDimension(spanHorizontal)} mm`;
    const textWidth = context.measureText(text).width, textY = below ? y + 13 : y - 5;
    context.fillStyle = "rgba(255,255,255,.88)"; context.fillRect((left+right-textWidth)/2-2,textY-10,textWidth+4,13);
    context.fillStyle = color; context.textAlign = "center"; context.fillText(text,(left+right)/2,textY);
  }
  if (spanVertical > 1e-9 && bottom - top > 24) {
    const rightSide = rawRight + 22 < width - 18;
    const x = Math.max(48,Math.min(width-28,rightSide ? right+10 : left-10));
    context.beginPath(); context.moveTo(x,top); context.lineTo(x,bottom);
    context.moveTo(x-4,top); context.lineTo(x+4,top); context.moveTo(x-4,bottom); context.lineTo(x+4,bottom); context.stroke();
    const text = `Δ${projection.vertical} ${formatDimension(spanVertical)} mm`;
    const textWidth = context.measureText(text).width;
    context.save(); context.translate(rightSide ? x+13 : x-13,(top+bottom)/2); context.rotate(-Math.PI/2);
    context.fillStyle = "rgba(255,255,255,.88)"; context.fillRect(-textWidth/2-2,-10,textWidth+4,13);
    context.fillStyle = color; context.textAlign = "center"; context.fillText(text,0,0); context.restore();
  }
  context.restore();
}

const projections = {
  xy: { horizontal:"X", vertical:"Y", project:p=>[p[0],p[1],p[2]], point:(a,b)=>[a,b,0] },
  xz: { horizontal:"X", vertical:"Z", project:p=>[p[0],p[2],p[1]], point:(a,b)=>[a,0,b] },
  yz: { horizontal:"Y", vertical:"Z", project:p=>[p[1],p[2],p[0]], point:(a,b)=>[0,a,b] }
};
function draw2d() {
  const { context,width,height } = prepareCanvas(canvas2d); const objects = visibleObjects();
  const projection = projections[projectionSelect.value]; const fit = fitProjection(allWorldPoints(objects),projection.project,width,height,48,state2d);
  drawGrid2d(context,fit,width,height,projection);
  objects.forEach(object => {
    context.save(); context.fillStyle=hexAlpha(object.color,.15); context.strokeStyle=object.color; context.lineWidth=1.45;
    object.faces.forEach(face => { pathPolygon(context,face.map(index=>fit.screen(object.points[index]))); context.fill(); });
    object.edges.forEach(edge => { const a=fit.screen(object.points[edge[0]]),b=fit.screen(object.points[edge[1]]);
      context.beginPath();context.moveTo(a[0],a[1]);context.lineTo(b[0],b[1]);context.stroke(); }); context.restore();
    if (directionsToggle.checked) object.vectors.forEach(vector => drawArrow(context,fit.screen(vector.origin),fit.screen(vectorEnd(vector)),object.color));
    if (labelsToggle.checked) {
      let anchor=fit.screen(object.center);
      if (object.vectors.length && directionsToggle.checked) anchor=fit.screen(vectorEnd(object.vectors[0]));
      drawLabel(context,anchor,`#${object.index} ${object.name} · ${object.material || "Not assigned"}`,object.color);
    }
  });
  if (dimensionsToggle.checked) drawDimensionLabels2d(context,fit,objects,projection,width,height);
}

function cameraProjector() {
  const cy=Math.cos(state3d.yaw),sy=Math.sin(state3d.yaw),cp=Math.cos(state3d.pitch),sp=Math.sin(state3d.pitch);
  const right=[-sy,cy,0], up=[-sp*cy,-sp*sy,cp], depth=[cp*cy,cp*sy,sp];
  return point => [point[0]*right[0]+point[1]*right[1]+point[2]*right[2],
    point[0]*up[0]+point[1]*up[1]+point[2]*up[2],
    point[0]*depth[0]+point[1]*depth[1]+point[2]*depth[2]];
}
function drawAxisTriad(context, projector, width, height) {
  const origin=[48,height-45], axes=[[[1,0,0],"X","#b32424"],[[0,1,0],"Y","#14866d"],[[0,0,1],"Z","#3366cc"]];
  axes.forEach(([axis,label,color])=>{ const p=projector(axis),end=[origin[0]+p[0]*27,origin[1]-p[1]*27];
    drawArrow(context,origin,end,color,1.4); context.save();context.fillStyle=color;context.font="600 11px Segoe UI";
    context.fillText(label,end[0]+3,end[1]-3);context.restore(); });
}
function draw3d() {
  const { context,width,height }=prepareCanvas(canvas3d); const objects=visibleObjects(); const projector=cameraProjector();
  const fit=fitProjection(allWorldPoints(objects),projector,width,height,42,state3d);
  const faces=[]; objects.forEach(object=>object.faces.forEach(face=>{ const points=face.map(index=>fit.screen(object.points[index]));
    faces.push({points,color:object.color,depth:points.reduce((sum,p)=>sum+p[2],0)/points.length}); }));
  faces.sort((a,b)=>a.depth-b.depth).forEach(face=>{ context.fillStyle=hexAlpha(face.color,.17);context.strokeStyle=hexAlpha(face.color,.45);
    context.lineWidth=.75;pathPolygon(context,face.points);context.fill();context.stroke(); });
  objects.forEach(object=>{ context.strokeStyle=object.color;context.lineWidth=1.45;
    object.edges.forEach(edge=>{ const a=fit.screen(object.points[edge[0]]),b=fit.screen(object.points[edge[1]]);
      context.beginPath();context.moveTo(a[0],a[1]);context.lineTo(b[0],b[1]);context.stroke(); });
    if(directionsToggle.checked)object.vectors.forEach(vector=>drawArrow(context,fit.screen(vector.origin),fit.screen(vectorEnd(vector)),object.color));
    if(labelsToggle.checked){ let anchor=fit.screen(object.center); if(object.vectors.length&&directionsToggle.checked)anchor=fit.screen(vectorEnd(object.vectors[0]));
      drawLabel(context,anchor,`#${object.index} ${object.name} · ${object.material || "Not assigned"}`,object.color); }
  }); drawAxisTriad(context,projector,width,height);
}
function redraw(){ draw2d(); draw3d(); }
function reset2dView(){state2d.zoom=1;state2d.panX=0;state2d.panY=0;draw2d();}
categoryInputs.forEach(input=>input.addEventListener("change",()=>{reset2dView();draw3d();}));
projectionSelect.addEventListener("change",reset2dView);
labelsToggle.addEventListener("change",redraw);
dimensionsToggle.addEventListener("change",draw2d);
directionsToggle.addEventListener("change",()=>{reset2dView();draw3d();});
document.getElementById("reset-2d-view").addEventListener("click",reset2dView);
canvas2d.addEventListener("pointerdown",event=>{state2d.dragging=true;state2d.x=event.clientX;state2d.y=event.clientY;canvas2d.setPointerCapture(event.pointerId);canvas2d.classList.add("dragging");});
canvas2d.addEventListener("pointermove",event=>{if(!state2d.dragging)return;state2d.panX+=event.clientX-state2d.x;state2d.panY+=event.clientY-state2d.y;state2d.x=event.clientX;state2d.y=event.clientY;draw2d();});
function end2dDrag(){state2d.dragging=false;canvas2d.classList.remove("dragging");}
canvas2d.addEventListener("pointerup",end2dDrag);canvas2d.addEventListener("pointercancel",end2dDrag);
canvas2d.addEventListener("wheel",event=>{event.preventDefault();const rect=canvas2d.getBoundingClientRect();const x=event.clientX-rect.left-rect.width/2;const y=event.clientY-rect.top-rect.height/2;const previous=state2d.zoom;const next=Math.max(.2,Math.min(40,previous*Math.exp(-event.deltaY*.001)));const ratio=next/previous;state2d.panX=x-(x-state2d.panX)*ratio;state2d.panY=y-(y-state2d.panY)*ratio;state2d.zoom=next;draw2d();},{passive:false});
canvas2d.addEventListener("dblclick",reset2dView);
document.getElementById("reset-view").addEventListener("click",()=>{state3d.yaw=-.78;state3d.pitch=.48;state3d.zoom=1;state3d.panX=0;state3d.panY=0;draw3d();});
canvas3d.addEventListener("contextmenu",event=>event.preventDefault());
canvas3d.addEventListener("pointerdown",event=>{state3d.dragging=true;state3d.dragMode=event.shiftKey||event.button!==0?"pan":dragMode3d.value;state3d.x=event.clientX;state3d.y=event.clientY;canvas3d.setPointerCapture(event.pointerId);canvas3d.classList.add("dragging");});
canvas3d.addEventListener("pointermove",event=>{if(!state3d.dragging)return;const dx=event.clientX-state3d.x,dy=event.clientY-state3d.y;if(state3d.dragMode==="pan"){state3d.panX+=dx;state3d.panY+=dy;}else{state3d.yaw+=dx*.008;state3d.pitch=Math.max(-1.45,Math.min(1.45,state3d.pitch-dy*.008));}state3d.x=event.clientX;state3d.y=event.clientY;draw3d();});
function endDrag(){state3d.dragging=false;canvas3d.classList.remove("dragging");}
canvas3d.addEventListener("pointerup",endDrag);canvas3d.addEventListener("pointercancel",endDrag);
canvas3d.addEventListener("wheel",event=>{event.preventDefault();state3d.zoom=Math.max(.3,Math.min(8,state3d.zoom*Math.exp(-event.deltaY*.001)));draw3d();},{passive:false});
canvas3d.addEventListener("dblclick",()=>document.getElementById("reset-view").click());

const search=document.getElementById("object-search"), cards=Array.from(document.querySelectorAll(".object-card"));
search.addEventListener("input",()=>{const query=search.value.trim().toLocaleLowerCase();cards.forEach(card=>card.classList.toggle("filtered",query&&!card.dataset.objectSearch.includes(query)));});
document.getElementById("expand-objects").addEventListener("click",()=>cards.filter(card=>!card.classList.contains("filtered")).forEach(card=>card.open=true));
document.getElementById("collapse-objects").addEventListener("click",()=>cards.forEach(card=>card.open=false));
if (window.ResizeObserver) new ResizeObserver(redraw).observe(document.querySelector(".drawings")); else window.addEventListener("resize",redraw);
window.addEventListener("hashchange",()=>activateTab(location.hash.slice(1),false));
const initialPanelId = tabPanels.some(panel=>panel.id===location.hash.slice(1))
  ? location.hash.slice(1) : "model-drawings";
activateTab(initialPanelId,false);
requestAnimationFrame(redraw);
</script>
</body>
</html>
'''
