"""Portable, prescription-derived side geometry referenced to pantoscopic tilt."""

import math


def build_system_side_view(prescription, chassis_geometries):
    """Describe one chassis, its mirrors, central projector field and pupil.

    Lengths are millimetres. Drawing points are (world Z, world Y). An X-only
    rotation is required so that the labelled lengths are true side lengths.
    Missing or ambiguous principal components do not produce a partial system.
    """
    if len(chassis_geometries) != 1:
        return None
    chassis = chassis_geometries[0]
    objects = prescription["objects"]
    by_index = {item.get("index"): item for item in objects}
    sources = [
        item
        for item in objects
        if item.get("type") == "source_two_angle" and item.get("fov_angles_deg") == [0.0, 0.0]
    ]
    pupils = [
        item
        for item in objects
        if item.get("type") == "detector_rectangle"
        and str(item.get("label") or item.get("comment", "")).casefold() == "pupil"
    ]
    mirrors = [
        item
        for item in objects
        if item.get("type") == "rectangular_volume"
        and "mirror" in str(item.get("comment", "")).casefold()
        and item.get("inside_of") == chassis["object_index"]
        and not item.get("ignore_rays")
        and not item.get("do_not_draw")
    ]
    if len(sources) != 1 or len(pupils) != 1 or not mirrors:
        return None

    p = chassis["pantoscopic_tilt_deg"]
    radians = math.radians(p)
    cosine, sine = math.cos(radians), math.sin(radians)
    chassis_object = by_index[chassis["object_index"]]
    origin = _vector3(chassis_object["position"], "chassis position")

    def place(point):
        z, y = point
        return [origin[2] + z * cosine - y * sine, origin[1] + y * cosine + z * sine]

    def component(item, half_width, half_height):
        tilt = _vector3(item.get("tilt_deg", [0.0, 0.0, 0.0]), f"Object {item['index']} tilt_deg")
        if any(abs(value) > 1.0e-6 for value in tilt[1:]):
            raise ValueError("dimensioned system side views require rotations about world X only")
        half_width, half_height = float(half_width), float(half_height)
        if min(half_width, half_height) <= 0.0:
            raise ValueError("system side-view components must have positive width and height")
        lean = _plane_angle(-float(tilt[0]))
        angle = math.radians(lean)
        position = _vector3(item["position"], f"Object {item['index']} position")
        z, y = position[2], position[1]
        dy, dz = y - origin[1], z - origin[2]
        return {
            "object_index": item["index"],
            "name": str(item.get("label") or item.get("comment", "")),
            "center_zy_mm": [z, y],
            "width_mm": 2.0 * half_width,
            "height_mm": 2.0 * half_height,
            "plane_lean_deg": lean,
            "plane_to_chassis_deg": _plane_angle(lean - p),
            "chassis_coordinates_mm": {
                "s": dy * cosine - dz * sine,
                "n": dy * sine + dz * cosine,
                "x": position[0] - origin[0],
            },
            "segment_zy_mm": [
                [z + half_height * math.sin(angle), y - half_height * math.cos(angle)],
                [z - half_height * math.sin(angle), y + half_height * math.cos(angle)],
            ],
        }

    mirror_parts = []
    for item in mirrors:
        data = item["data"]
        if any(
            abs(float(data.get(second, data[first])) - float(data[first])) > 1.0e-6
            for first, second in (
                ("x1_half_width", "x2_half_width"),
                ("y1_half_width", "y2_half_width"),
            )
        ):
            raise ValueError("dimensioned mirror side views require parallel rectangular faces")
        mirror_parts.append(component(item, data["x1_half_width"], data["y1_half_width"]))
    mirror_parts.sort(key=lambda item: item["chassis_coordinates_mm"]["s"], reverse=True)
    for number, item in enumerate(mirror_parts):
        item["label"] = f"M{number}"

    source = sources[0]
    projector = component(source, source["data"]["half_width_x"], source["data"]["half_width_y"])
    direction = _vector3(source["intended_direction"], "projector intended_direction")
    norm = math.sqrt(sum(value * value for value in direction))
    if norm <= 0.0 or abs(direction[0]) > norm * 1.0e-6:
        raise ValueError("the central projector axis must lie in the world Y–Z plane")
    q = math.degrees(math.atan2(direction[2], -direction[1]))
    projector.update(
        {
            "axis_tilt_deg": q,
            "axis_to_chassis_deg": q - p,
            "direction_zy": [direction[2] / norm, direction[1] / norm],
        }
    )
    pupil = pupils[0]
    pupil = component(pupil, pupil["data"]["half_width_x"], pupil["data"]["half_width_y"])

    aperture = None
    apertures = [
        item
        for item in objects
        if item.get("type") == "boolean_native"
        and str(item.get("label", "")).casefold() == "aperture"
    ]
    if len(apertures) == 1:
        item = apertures[0]
        outer = by_index[item["data"]["object_a"]]["data"]
        inner = by_index[item["data"]["object_b"]]["data"]
        aperture = component(item, outer["x1_half_width"], outer["y1_half_width"])
        aperture["clear_width_mm"] = 2.0 * float(inner["x1_half_width"])
        aperture["clear_height_mm"] = 2.0 * float(inner["y1_half_width"])
        aperture["clear_segment_zy_mm"] = component(
            item, inner["x1_half_width"], inner["y1_half_width"]
        )["segment_zy_mm"]

    local_corners = chassis["drawing"]["cross_section_zy_mm"]
    outline = [place(point) for point in local_corners]
    chassis_part = dict(chassis)
    chassis_part.update(
        {
            "origin_zy_mm": [origin[2], origin[1]],
            "outline_zy_mm": outline,
            "length_segment_zy_mm": outline[:2],
            "thickness_segment_zy_mm": [
                outline[0],
                place([local_corners[2][0], local_corners[0][1]]),
            ],
            "end_face_world_angle_deg": p - chassis["prism_angle_deg"],
            "corner_angles_deg": _corner_angles(local_corners),
        }
    )
    projector["entry_point_zy_mm"] = _ray_entry(
        projector["center_zy_mm"], projector["direction_zy"], outline
    )
    entry = projector["entry_point_zy_mm"]
    projector["entry_distance_mm"] = (
        math.hypot(entry[0] - projector["center_zy_mm"][0], entry[1] - projector["center_zy_mm"][1])
        if entry is not None
        else None
    )

    gap = None
    first, second = outline[2:4]
    pupil_z, pupil_y = pupil["center_zy_mm"]
    if abs(second[1] - first[1]) > 1.0e-9:
        fraction = (pupil_y - first[1]) / (second[1] - first[1])
        if 0.0 <= fraction <= 1.0:
            face_z = first[0] + fraction * (second[0] - first[0])
            gap = {
                "distance_mm": pupil_z - face_z,
                "segment_zy_mm": [[face_z, pupil_y], [pupil_z, pupil_y]],
            }

    pitches = []
    for index in range(len(mirror_parts) - 1):
        first, second = mirror_parts[index : index + 2]
        dz, dy = [second["center_zy_mm"][axis] - first["center_zy_mm"][axis] for axis in (0, 1)]
        pitches.append(
            {
                "from": first["label"],
                "to": second["label"],
                "pitch_mm": -(dy * cosine - dz * sine),
                "normal_offset_mm": dy * sine + dz * cosine,
                "delta_y_mm": dy,
                "delta_z_mm": dz,
                "segment_zy_mm": [first["center_zy_mm"], second["center_zy_mm"]],
            }
        )

    return {
        "coordinate_frame": "World Y–Z side projection; +Z right, +Y up",
        "length_unit": "mm",
        "pantoscopic_tilt_deg": p,
        "chassis": chassis_part,
        "projector": projector,
        "pupil": pupil,
        "aperture": aperture,
        "mirrors": mirror_parts,
        "mirror_pitches": pitches,
        "pupil_gap": gap,
    }


def _vector3(value, label):
    """Validate XYZ input before indexing it or deriving diagram coordinates."""
    message = f"{label} must contain three finite numbers"
    if not isinstance(value, (list, tuple)) or len(value) != 3:
        raise ValueError(message)
    try:
        result = tuple(float(component) for component in value)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError(message) from error
    if any(isinstance(component, bool) for component in value) or not all(
        math.isfinite(component) for component in result
    ):
        raise ValueError(message)
    return result


def _plane_angle(value):
    """Signed lean of an undirected plane from +Y toward −Z."""
    return (value + 90.0) % 180.0 - 90.0


def _corner_angles(outline):
    """Interior angles at A (back/lower), B, C, D around the Y–Z section."""
    result = {}
    for index, point in enumerate(outline):
        previous, following = outline[index - 1], outline[(index + 1) % len(outline)]
        first = [previous[axis] - point[axis] for axis in (0, 1)]
        second = [following[axis] - point[axis] for axis in (0, 1)]
        cosine = sum(first[axis] * second[axis] for axis in (0, 1)) / (
            math.hypot(*first) * math.hypot(*second)
        )
        result["ABCD"[index]] = math.degrees(math.acos(max(-1.0, min(1.0, cosine))))
    return result


def _ray_entry(origin, direction, outline):
    """First intersection of the incident axis with the chassis outline."""
    distances = []
    for index, first in enumerate(outline):
        second = outline[(index + 1) % len(outline)]
        edge = [second[axis] - first[axis] for axis in (0, 1)]
        offset = [first[axis] - origin[axis] for axis in (0, 1)]
        denominator = direction[0] * edge[1] - direction[1] * edge[0]
        if abs(denominator) <= 1.0e-12:
            continue
        distance = (offset[0] * edge[1] - offset[1] * edge[0]) / denominator
        fraction = (offset[0] * direction[1] - offset[1] * direction[0]) / denominator
        if distance >= 0.0 and 0.0 <= fraction <= 1.0:
            distances.append(distance)
    if not distances:
        return None
    return [origin[axis] + min(distances) * direction[axis] for axis in (0, 1)]
