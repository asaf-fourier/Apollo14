"""Build the portable Zemax model-description report.

The report is generated on the OpticStudio computer from the exact
``prescription.json`` used to build the non-sequential model.  Referenced
Polygon Object files are parsed as numeric geometry as well, so the drawing
and the tables share the same source data as the built ``.zmx`` file.

Only the Python standard library is used.  This module and its HTML template
are copied into every export bundle and must remain compatible with Python
3.8, which is still common on OpticStudio workstations.
"""

import hashlib
import json
import math
from pathlib import Path

if __package__:  # Imported as part of Apollo14.
    from .html_plotting import REPORT_LAYOUT_VERSION
    from .mirror_geometry import calculate_mirror_geometry
    from .system_side_view import build_system_side_view
    from .zemax_model_report_template import render_model_description_html
else:  # Imported from the flat reporting directory in a generated bundle.
    from html_plotting import REPORT_LAYOUT_VERSION  # type: ignore[no-redef]
    from mirror_geometry import calculate_mirror_geometry  # type: ignore[no-redef]
    from system_side_view import build_system_side_view  # type: ignore[no-redef]
    from zemax_model_report_template import (  # type: ignore[no-redef]
        render_model_description_html,
    )


SCHEMA_VERSION = 1
REPORT_NAME = "zemax_model_description"
REPORT_TITLE = "Zemax model description"

_CATEGORY_LABELS = {
    "chassis": "Chassis and polygon solids",
    "mirrors": "Mirrors",
    "apertures": "Apertures",
    "detectors": "Detectors",
    "sources": "Projector fields",
    "helpers": "Construction objects",
    "other": "Other objects",
}
_CATEGORY_COLORS = {
    "chassis": "#4f7294",
    "mirrors": "#c68a22",
    "apertures": "#c84c5a",
    "detectors": "#23856f",
    "sources": "#7254b3",
    "helpers": "#8b949e",
    "other": "#59636e",
}


def write_model_description_report(prescription, output_directory, model_directory=None):
    """Write the 2D/3D model page and return its report-index record.

    ``model_directory`` is the bundle directory containing any ``.POB`` files
    referenced by the prescription.  The report is still written when a
    referenced polygon cannot be read; the omission is explicit in both the
    HTML and ``report.json`` rather than silently substituting geometry.
    """
    output_directory = Path(output_directory)
    model_directory = Path(
        output_directory.parent if model_directory is None else model_directory
    )
    report = build_model_description(prescription, model_directory)

    report_directory = output_directory / "reports" / REPORT_NAME
    report_directory.mkdir(parents=True, exist_ok=True)
    json_path = report_directory / "report.json"
    json_path.write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    prescription_href = (Path("..") / ".." / ".." / "prescription.json").as_posix()
    polygon_hrefs = {
        file_name: (Path("..") / ".." / ".." / file_name).as_posix()
        for file_name in report["polygon_geometry"]
    }
    html_path = report_directory / "index.html"
    html_path.write_text(
        render_model_description_html(
            report,
            prescription_href=prescription_href,
            report_json_href="report.json",
            polygon_hrefs=polygon_hrefs,
            layout_version=REPORT_LAYOUT_VERSION,
        ),
        encoding="utf-8",
    )

    object_count = report["summary"]["object_count"]
    dimensioned_parts = []
    if report["mirror_geometry"] is not None:
        dimensioned_parts.append("dimensioned mirror stack")
    if report["chassis_geometry"]:
        dimensioned_parts.append("dimensioned chassis")
    if report["system_side_view"] is not None:
        dimensioned_parts.append("system side view")
    if not dimensioned_parts:
        detail = f"{object_count} objects · 2D/3D geometry and numeric input tables"
    else:
        detail = (
            f"{object_count} objects · 2D/3D geometry, {', '.join(dimensioned_parts)}, "
            "and numeric input tables"
        )
    return {
        "report_name": REPORT_NAME,
        "title": REPORT_TITLE,
        "html": html_path.relative_to(output_directory).as_posix(),
        "json": json_path.relative_to(output_directory).as_posix(),
        "detail": detail,
    }


def build_model_description(prescription, model_directory=None):
    """Return a JSON-safe model report derived from one prescription mapping."""
    prescription = _json_copy(prescription, "Zemax prescription")
    if not isinstance(prescription, dict):
        raise TypeError("Zemax prescription must be a mapping.")
    objects = prescription.get("objects")
    if not isinstance(objects, list):
        raise ValueError("Zemax prescription objects must be a list.")
    for object_number, optical_object in enumerate(objects, start=1):
        if not isinstance(optical_object, dict):
            raise ValueError(
                f"Zemax prescription object {object_number} must be a mapping."
            )

    model_directory = Path(".") if model_directory is None else Path(model_directory)
    polygon_geometry, polygon_warnings = _load_polygon_geometry(
        objects, model_directory
    )
    categories = {
        str(optical_object.get("index", sequence_number)): _object_category(
            optical_object
        )
        for sequence_number, optical_object in enumerate(objects, start=1)
    }
    scene, scene_warnings = _build_scene(objects, polygon_geometry, categories)
    analyses = prescription.get("analyses", {})
    if not isinstance(analyses, dict):
        raise ValueError("Zemax prescription analyses must be a mapping.")
    mirror_geometry = calculate_mirror_geometry(analyses.get("mirror_geometry"))
    chassis_geometry, chassis_warnings = _build_chassis_geometry(
        objects, polygon_geometry, categories
    )
    try:
        system_side_view = build_system_side_view(prescription, chassis_geometry)
    except (KeyError, TypeError, ValueError) as error:
        system_side_view = None
        scene_warnings.append(f"Dimensioned system side view was omitted: {error}")
    counts = {}
    for category in categories.values():
        counts[category] = counts.get(category, 0) + 1

    return {
        "schema": "apollo14.zemax_model_description",
        "schema_version": SCHEMA_VERSION,
        "title": REPORT_TITLE,
        "source": {
            "prescription": "prescription.json",
            "polygon_files": sorted(polygon_geometry),
            "coordinate_frame": "Zemax global XYZ",
            "length_unit": prescription.get("units", {}).get("lens", "mm"),
            "rotation_convention": "R = Rx(tilt_x) · Ry(tilt_y) · Rz(tilt_z)",
        },
        "summary": {
            "object_count": len(objects),
            "drawable_object_count": len(scene["objects"]),
            "category_counts": counts,
        },
        "category_labels": dict(_CATEGORY_LABELS),
        "object_categories": categories,
        "prescription": prescription,
        "polygon_geometry": polygon_geometry,
        "scene": scene,
        "mirror_geometry": mirror_geometry,
        "chassis_geometry": chassis_geometry,
        "system_side_view": system_side_view,
        "warnings": polygon_warnings + scene_warnings + chassis_warnings,
    }


def _json_copy(value, label):
    """Copy and validate data using the same constraints as the report file."""
    try:
        return json.loads(json.dumps(value, allow_nan=False))
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must contain only finite JSON data.") from error


def _object_category(optical_object):
    object_type = str(optical_object.get("type", ""))
    comment = str(optical_object.get("comment", "")).casefold()
    if optical_object.get("do_not_draw") or optical_object.get("ignore_rays"):
        return "helpers"
    if object_type == "polygon":
        return "chassis"
    if object_type == "boolean_native" or "aperture" in comment:
        return "apertures"
    if object_type == "detector_rectangle":
        return "detectors"
    if object_type == "source_two_angle":
        return "sources"
    if object_type == "rectangular_volume" and "mirror" in comment:
        return "mirrors"
    return "other"


def _load_polygon_geometry(objects, model_directory):
    geometry = {}
    warnings = []
    for optical_object in objects:
        file_name = optical_object.get("data", {}).get("polygon_file")
        if not file_name or file_name in geometry:
            continue
        try:
            path = _contained_model_path(model_directory, file_name)
            raw = path.read_bytes()
            parsed = _parse_polygon_object(raw.decode("utf-8-sig"), file_name)
            parsed["sha256"] = hashlib.sha256(raw).hexdigest()
            parsed["byte_count"] = len(raw)
            geometry[file_name] = parsed
        except (OSError, UnicodeError, ValueError) as error:
            geometry[file_name] = {
                "file_name": file_name,
                "vertices_local_mm": [],
                "facets": [],
                "error": str(error),
            }
            warnings.append(
                f"Could not load polygon geometry from {file_name!r}: {error}"
            )
    return geometry, warnings


def _contained_model_path(model_directory, file_name):
    if not isinstance(file_name, str) or not file_name.strip():
        raise ValueError("Polygon file name must be non-empty text.")
    root = model_directory.resolve()
    path = (root / file_name).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(
            f"Polygon file {file_name!r} resolves outside the model directory."
        ) from error
    return path


def _parse_polygon_object(text, file_name):
    """Parse the numeric subset of Zemax's ASCII Polygon Object format."""
    vertices_by_number = {}
    facets = []
    comments = []
    for line_number, raw_line in enumerate(text.splitlines(), start=1):
        line = raw_line.strip()
        if not line:
            continue
        if line.startswith("!"):
            comments.append(line[1:].strip())
            continue
        fields = line.split()
        code = fields[0].upper()
        try:
            if code == "V" and len(fields) == 5:
                vertex_number = int(fields[1])
                if vertex_number <= 0 or vertex_number in vertices_by_number:
                    raise ValueError("vertex numbers must be unique positive integers")
                vertices_by_number[vertex_number] = [
                    _finite_float(value, "polygon vertex coordinate")
                    for value in fields[2:5]
                ]
            elif code in {"T", "R"}:
                vertex_count = 3 if code == "T" else 4
                if len(fields) != vertex_count + 3:
                    raise ValueError(
                        f"{code} records require {vertex_count + 3} fields"
                    )
                facets.append(
                    {
                        "vertex_numbers": [
                            int(value) for value in fields[1 : 1 + vertex_count]
                        ],
                        "is_reflective": int(fields[1 + vertex_count]),
                        "face_number": int(fields[2 + vertex_count]),
                    }
                )
            else:
                raise ValueError(f"unsupported Polygon Object record {code!r}")
        except (TypeError, ValueError) as error:
            raise ValueError(
                f"{file_name}, line {line_number}: {error}"
            ) from error

    if not vertices_by_number:
        raise ValueError(f"Polygon Object {file_name!r} contains no vertices.")
    vertex_numbers = sorted(vertices_by_number)
    if vertex_numbers != list(range(1, len(vertex_numbers) + 1)):
        raise ValueError(
            f"Polygon Object {file_name!r} vertex numbers must be contiguous from 1."
        )
    for facet in facets:
        unknown = [
            number
            for number in facet["vertex_numbers"]
            if number not in vertices_by_number
        ]
        if unknown:
            raise ValueError(
                f"Polygon Object {file_name!r} facet references unknown vertices {unknown}."
            )
    return {
        "file_name": file_name,
        "comments": comments,
        "vertices_local_mm": [vertices_by_number[number] for number in vertex_numbers],
        "facets": facets,
    }


def _build_scene(objects, polygon_geometry, categories):
    by_index = {
        optical_object.get("index", sequence_number): optical_object
        for sequence_number, optical_object in enumerate(objects, start=1)
    }
    scene_objects = []
    warnings = []
    for sequence_number, optical_object in enumerate(objects, start=1):
        index = optical_object.get("index", sequence_number)
        category = categories[str(index)]
        if category == "helpers":
            continue
        try:
            drawable = _drawable_object(
                optical_object,
                by_index,
                polygon_geometry,
                category,
            )
        except (TypeError, ValueError) as error:
            warnings.append(
                f"Object {index} ({_object_name(optical_object)}) was omitted from "
                f"the drawings: {error}"
            )
            continue
        if drawable is not None:
            scene_objects.append(drawable)

    bounds = _scene_bounds(scene_objects)
    span = max(
        bounds["maximum"][axis] - bounds["minimum"][axis]
        for axis in range(3)
    )
    direction_length = max(span * 0.18, 1.0)
    return {
        "coordinate_frame": "Zemax global XYZ",
        "length_unit": "mm",
        "bounds": bounds,
        "direction_arrow_length_mm": direction_length,
        "category_colors": dict(_CATEGORY_COLORS),
        "objects": scene_objects,
    }, warnings


def _build_chassis_geometry(objects, polygon_geometry, categories):
    """Measure exported sheared blocks in their untilted local frame.

    A block's face length excludes its end-face shear; the full local Y
    envelope includes it. Pantoscopic tilt uses Perseus's sign convention:
    positive pantoscopic tilt is a negative Zemax rotation about world X.
    Other polygon shapes remain available in the general 2D/3D drawings.
    """
    geometries = []
    warnings = []
    for sequence_number, optical_object in enumerate(objects, start=1):
        index = optical_object.get("index", sequence_number)
        if categories[str(index)] != "chassis":
            continue
        file_name = optical_object.get("data", {}).get("polygon_file")
        vertices = polygon_geometry.get(file_name, {}).get("vertices_local_mm", [])
        if len(vertices) != 8:
            continue
        minimum = [min(point[axis] for point in vertices) for axis in range(3)]
        maximum = [max(point[axis] for point in vertices) for axis in range(3)]
        thickness = maximum[2] - minimum[2]
        if thickness <= 0.0:
            continue
        # Saved world coordinates can be rounded before their inverse rotation.
        # Allow one micrometre of corner noise when recognizing a sheared block.
        tolerance = 1.0e-3
        lower = [point for point in vertices if abs(point[2] - minimum[2]) <= tolerance]
        upper = [point for point in vertices if abs(point[2] - maximum[2]) <= tolerance]
        if len(lower) != 4 or len(upper) != 4:
            continue
        low_y = min(point[1] for point in lower)
        high_y = max(point[1] for point in lower)
        length = high_y - low_y
        width = maximum[0] - minimum[0]
        shear_y = sum(point[1] for point in upper) / 4.0 - (low_y + high_y) / 2.0
        expected = [
            [x, y + offset, z]
            for z, offset in ((minimum[2], 0.0), (maximum[2], shear_y))
            for x in (minimum[0], maximum[0])
            for y in (low_y, high_y)
        ]
        if min(width, length) <= 0.0 or not all(
            sum(
                all(abs(point[axis] - corner[axis]) <= tolerance for axis in range(3))
                for point in vertices
            ) == 1
            for corner in expected
        ):
            continue
        try:
            tilt = _triple(optical_object.get("tilt_deg", [0.0, 0.0, 0.0]), "tilt_deg")
        except ValueError as error:
            warnings.append(f"Object {index} chassis dimensions were omitted: {error}")
            continue
        if abs(tilt[1]) > 1.0e-8 or abs(tilt[2]) > 1.0e-8:
            warnings.append(
                f"Object {index} chassis dimensions were omitted: pantoscopic tilt "
                "requires a chassis rotation about world X only."
            )
            continue
        geometries.append({
            "object_index": index,
            "name": _object_name(optical_object),
            "polygon_file": file_name,
            "width_mm": width,
            "length_mm": length,
            "thickness_mm": thickness,
            "shear_y_mm": shear_y,
            "local_y_extent_mm": length + abs(shear_y),
            "end_face_edge_mm": math.hypot(thickness, shear_y),
            "prism_angle_deg": math.degrees(math.atan2(-shear_y, thickness)) if shear_y else 0.0,
            "end_face_to_chassis_deg": math.degrees(math.atan2(thickness, abs(shear_y))),
            "pantoscopic_tilt_deg": -tilt[0] if tilt[0] else 0.0,
            "tilt_x_deg": tilt[0],
            "drawing": {
                "cross_section_zy_mm": [
                    [minimum[2], low_y],
                    [minimum[2], high_y],
                    [maximum[2], high_y + shear_y],
                    [maximum[2], low_y + shear_y],
                ],
            },
        })
    return geometries, warnings


def _drawable_object(optical_object, by_index, polygon_geometry, category):
    object_type = optical_object.get("type", "")
    position = _triple(optical_object.get("position", [0.0, 0.0, 0.0]), "position")
    tilt = _triple(optical_object.get("tilt_deg", [0.0, 0.0, 0.0]), "tilt_deg")
    rotation = _rotation_matrix(*tilt)
    data = optical_object.get("data", {})
    if not isinstance(data, dict):
        raise ValueError("data must be a mapping")

    points = []
    faces = []
    edges = []
    vectors = []
    if object_type == "polygon":
        polygon_file = data.get("polygon_file")
        polygon = polygon_geometry.get(polygon_file, {})
        local_points = polygon.get("vertices_local_mm", [])
        if not local_points:
            raise ValueError(f"polygon file {polygon_file!r} has no readable vertices")
        points = [_transform_point(point, rotation, position) for point in local_points]
        faces = [
            [number - 1 for number in facet["vertex_numbers"]]
            for facet in polygon.get("facets", [])
        ]
        edges = _edges_from_faces(faces)
    elif object_type == "rectangular_volume":
        local_points, faces, edges = _rectangular_volume_geometry(data)
        points = [_transform_point(point, rotation, position) for point in local_points]
    elif object_type in {"detector_rectangle", "source_two_angle"}:
        local_points, faces, edges = _rectangle_geometry(data)
        points = [_transform_point(point, rotation, position) for point in local_points]
        if object_type == "source_two_angle":
            direction = _triple(
                optical_object.get("intended_direction"), "intended_direction"
            )
            norm = math.sqrt(sum(value * value for value in direction))
            if norm <= 0.0:
                raise ValueError("intended_direction must be non-zero")
            vectors.append(
                {
                    "role": "projector direction",
                    "origin": list(position),
                    "direction": [value / norm for value in direction],
                }
            )
    elif object_type == "boolean_native":
        local_points, faces, edges = _boolean_aperture_geometry(data, by_index)
        points = [_transform_point(point, rotation, position) for point in local_points]
    else:
        points = [list(position)]

    return {
        "index": optical_object.get("index"),
        "name": _object_name(optical_object),
        "material": optical_object.get("material", ""),
        "category": category,
        "color": _CATEGORY_COLORS.get(category, _CATEGORY_COLORS["other"]),
        "center": list(position),
        "points": points,
        "faces": faces,
        "edges": edges,
        "vectors": vectors,
    }


def _object_name(optical_object):
    return str(
        optical_object.get("label")
        or optical_object.get("comment")
        or f"object_{optical_object.get('index', '?')}"
    )


def _rectangular_volume_geometry(data):
    x1 = _nonnegative_float(data.get("x1_half_width"), "x1_half_width")
    y1 = _nonnegative_float(data.get("y1_half_width"), "y1_half_width")
    x2 = _nonnegative_float(data.get("x2_half_width", x1), "x2_half_width")
    y2 = _nonnegative_float(data.get("y2_half_width", y1), "y2_half_width")
    half_z = _nonnegative_float(data.get("z_length"), "z_length") / 2.0
    points = [
        [-x1, -y1, -half_z],
        [x1, -y1, -half_z],
        [x1, y1, -half_z],
        [-x1, y1, -half_z],
        [-x2, -y2, half_z],
        [x2, -y2, half_z],
        [x2, y2, half_z],
        [-x2, y2, half_z],
    ]
    faces = [
        [0, 1, 2, 3],
        [4, 5, 6, 7],
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
    return points, faces, _edges_from_faces(faces)


def _rectangle_geometry(data):
    half_x = _nonnegative_float(data.get("half_width_x"), "half_width_x")
    half_y = _nonnegative_float(data.get("half_width_y"), "half_width_y")
    points = [
        [-half_x, -half_y, 0.0],
        [half_x, -half_y, 0.0],
        [half_x, half_y, 0.0],
        [-half_x, half_y, 0.0],
    ]
    faces = [[0, 1, 2, 3]]
    return points, faces, _edges_from_faces(faces)


def _boolean_aperture_geometry(data, by_index):
    object_a = by_index.get(data.get("object_a"))
    object_b = by_index.get(data.get("object_b"))
    if object_a is None or object_b is None:
        raise ValueError("Boolean Native operands do not reference exported objects")
    outer = object_a.get("data", {})
    inner = object_b.get("data", {})
    outer_x = _nonnegative_float(outer.get("x1_half_width"), "outer x half width")
    outer_y = _nonnegative_float(outer.get("y1_half_width"), "outer y half width")
    inner_x = _nonnegative_float(inner.get("x1_half_width"), "inner x half width")
    inner_y = _nonnegative_float(inner.get("y1_half_width"), "inner y half width")
    if inner_x > outer_x or inner_y > outer_y:
        raise ValueError("Boolean aperture inner rectangle exceeds its outer rectangle")
    points = [
        [-outer_x, -outer_y, 0.0],
        [outer_x, -outer_y, 0.0],
        [outer_x, outer_y, 0.0],
        [-outer_x, outer_y, 0.0],
        [-inner_x, -inner_y, 0.0],
        [inner_x, -inner_y, 0.0],
        [inner_x, inner_y, 0.0],
        [-inner_x, inner_y, 0.0],
    ]
    faces = [
        [0, 1, 5, 4],
        [1, 2, 6, 5],
        [2, 3, 7, 6],
        [3, 0, 4, 7],
    ]
    return points, faces, _edges_from_faces(faces)


def _rotation_matrix(tilt_x_deg, tilt_y_deg, tilt_z_deg):
    """Match the exporter's local-to-world ``Rx · Ry · Rz`` convention."""
    x = math.radians(tilt_x_deg)
    y = math.radians(tilt_y_deg)
    z = math.radians(tilt_z_deg)
    rx = (
        (1.0, 0.0, 0.0),
        (0.0, math.cos(x), -math.sin(x)),
        (0.0, math.sin(x), math.cos(x)),
    )
    ry = (
        (math.cos(y), 0.0, math.sin(y)),
        (0.0, 1.0, 0.0),
        (-math.sin(y), 0.0, math.cos(y)),
    )
    rz = (
        (math.cos(z), -math.sin(z), 0.0),
        (math.sin(z), math.cos(z), 0.0),
        (0.0, 0.0, 1.0),
    )
    return _matrix_product(_matrix_product(rx, ry), rz)


def _matrix_product(first, second):
    return tuple(
        tuple(
            sum(first[row][inner] * second[inner][column] for inner in range(3))
            for column in range(3)
        )
        for row in range(3)
    )


def _transform_point(point, rotation, position):
    point = _triple(point, "geometry point")
    return [
        position[row] + sum(rotation[row][column] * point[column] for column in range(3))
        for row in range(3)
    ]


def _edges_from_faces(faces):
    edges = set()
    for face in faces:
        if len(face) < 2:
            continue
        for edge_index, start in enumerate(face):
            end = face[(edge_index + 1) % len(face)]
            edges.add(tuple(sorted((int(start), int(end)))))
    return [list(edge) for edge in sorted(edges)]


def _scene_bounds(scene_objects):
    points = []
    for scene_object in scene_objects:
        points.extend(scene_object["points"])
        points.append(scene_object["center"])
    if not points:
        points = [[-1.0, -1.0, -1.0], [1.0, 1.0, 1.0]]
    minimum = [min(point[axis] for point in points) for axis in range(3)]
    maximum = [max(point[axis] for point in points) for axis in range(3)]
    for axis in range(3):
        if maximum[axis] == minimum[axis]:
            minimum[axis] -= 0.5
            maximum[axis] += 0.5
    return {"minimum": minimum, "maximum": maximum}


def _triple(value, label):
    if isinstance(value, (str, bytes)) or not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must contain three finite numbers")
    if len(value) != 3:
        raise ValueError(f"{label} must contain three finite numbers")
    return tuple(_finite_float(item, label) for item in value)


def _finite_float(value, label):
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number")
    try:
        result = float(value)
    except (TypeError, ValueError) as error:
        raise ValueError(f"{label} must be a finite number") from error
    if not math.isfinite(result):
        raise ValueError(f"{label} must be a finite number")
    return result


def _nonnegative_float(value, label):
    result = _finite_float(value, label)
    if result < 0.0:
        raise ValueError(f"{label} must be non-negative")
    return result
