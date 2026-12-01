"""Portable intensity-threshold report for a completed eyebox flux cube.

The generated Zemax runner already holds every independently traced field in a
``PositionSpaceCube``.  This module turns that cube into the interactive
eyebox hit-angle page without another ray trace and without NumPy.  Keeping the
generator in the portable reporting package makes the page available on the
OpticStudio host and to local tests through the same code path.
"""

import base64
import csv
import json
import math
import os
import sys
from array import array
from pathlib import Path

if __package__:  # Imported as part of Apollo14.
    from .eyebox_hit_angles_template import HTML_TEMPLATE
    from .html_plotting import REPORT_LAYOUT_VERSION
    from .position_space_common import (
        DETECTOR_FLUX_UNIT,
        _fov_angles_deg,
        _pixel_centers,
        _slug,
        _source_label,
        _source_sweep_power,
    )
    from .report_interactions import json_for_script, with_report_interactions
else:  # Imported from the flat reporting directory in a generated bundle.
    from eyebox_hit_angles_template import HTML_TEMPLATE  # type: ignore[no-redef]
    from html_plotting import REPORT_LAYOUT_VERSION  # type: ignore[no-redef]
    from position_space_common import (  # type: ignore[no-redef]
        DETECTOR_FLUX_UNIT,
        _fov_angles_deg,
        _pixel_centers,
        _slug,
        _source_label,
        _source_sweep_power,
    )
    from report_interactions import (  # type: ignore[no-redef]
        json_for_script,
        with_report_interactions,
    )

SCHEMA = "apollo14.eyebox_hit_angles"
SCHEMA_VERSION = 2
REPORT_NAME = "eyebox_hit_angles"
REPORT_TITLE = "Projector angles that hit the eyebox"
DEFAULT_THRESHOLD_PERCENT = 50
THRESHOLD_STEP_PERCENT = 5
SPATIAL_WINDOW_FRACTION = 0.05


def write_zemax_eyebox_hit_angle_report(
    cube,
    output_directory,
    *,
    report_name=REPORT_NAME,
    incidence_reference=None,
):
    """Write the self-contained page, compact JSON, and all-field CSV.

    Args:
        cube: A completed position-space response cube for the eyebox detector.
        output_directory: Root ``out`` directory of the Zemax bundle.
        report_name: Stable subdirectory name under ``out/reports``.
        incidence_reference: Optional portable mapping containing one nominal
            incidence angle for every field.  The flux-only Zemax detector cube
            does not contain individual ray directions, so the report states
            that limitation when this mapping is absent.
    """
    cube.assert_complete()
    if not cube.fov_angles_available:
        raise ValueError("Eyebox hit-angle reporting requires FOV angles for every field.")

    output_directory = Path(output_directory)
    report_directory = output_directory / "reports" / str(report_name)
    report_directory.mkdir(parents=True, exist_ok=True)
    html_path = report_directory / "index.html"
    json_path = report_directory / "report.json"
    csv_path = report_directory / "angle_hits.csv"
    detector_directory = output_directory / _slug(cube.detector_label)

    analysis = _analyse_cube(cube, incidence_reference)
    files = {
        "html": html_path.name,
        "json": json_path.name,
        "csv": csv_path.name,
        "source_npz": _relative_link(detector_directory / "position_space.npz", report_directory),
        "source_metadata": _relative_link(
            detector_directory / "position_space.json", report_directory
        ),
        "source_incidence_angles": None,
        "source_detector_html": _relative_link(
            detector_directory / "position_space.html", report_directory
        ),
    }

    payload = _report_payload(cube, analysis, files, include_intensity=False)
    json_path.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    _write_angle_csv(csv_path, analysis["samples"])

    browser_payload = _report_payload(cube, analysis, files, include_intensity=True)
    serialized = json_for_script(browser_payload)
    html_path.write_text(
        with_report_interactions(
            HTML_TEMPLATE.replace("__REPORT_LAYOUT_VERSION__", REPORT_LAYOUT_VERSION).replace(
                "__EYEBOX_HIT_ANGLE_DATA__", serialized
            )
        ),
        encoding="utf-8",
    )
    return {
        "report_name": str(report_name),
        "title": REPORT_TITLE,
        "detail": "Continuous eyebox hit intensity by sampled projector angle",
        "detector_label": cube.detector_label,
        "html": _relative_link(html_path, output_directory),
        "json": _relative_link(json_path, output_directory),
        "csv": _relative_link(csv_path, output_directory),
    }


def _analyse_cube(cube, incidence_reference):
    """Return locally averaged intensities and per-field numeric summaries."""
    fields = _field_records(cube.sources)
    window_pixels = _spatial_window_size(
        cube.pixels_y, cube.pixels_x, SPATIAL_WINDOW_FRACTION
    )
    spatial_intensity = array("d")
    maximum_raw_flux = 0.0
    positive_hit_count = 0
    raw_fields = []
    for field_index in range(len(fields)):
        raw_flux = cube.flat_field(field_index)
        raw_fields.append(raw_flux)
        if raw_flux:
            maximum_raw_flux = max(maximum_raw_flux, max(raw_flux))
            positive_hit_count += sum(value > 0.0 for value in raw_flux)
        spatial_intensity.extend(
            _local_mean_field(raw_flux, cube.pixels_y, cube.pixels_x, window_pixels)
        )

    maximum_spatial_intensity = max(spatial_intensity, default=0.0)
    pixel_count = cube.pixels_y * cube.pixels_x
    samples = []
    maximum_position = None
    maximum_index = -1
    for field_index, field in enumerate(fields):
        raw_flux = raw_fields[field_index]
        offset = field_index * pixel_count
        spatial_field = spatial_intensity[offset : offset + pixel_count]
        spatial_peak = max(spatial_field, default=0.0)
        if spatial_peak >= maximum_spatial_intensity and spatial_peak > 0.0:
            maximum_index = offset + spatial_field.index(spatial_peak)
        total_flux = math.fsum(raw_flux)
        illuminated_count = sum(value > 0.0 for value in raw_flux)
        sample = dict(field)
        sample.update(
            {
                "source_sweep_power": _source_sweep_power(cube.sources[field_index]),
                "total_flux": total_flux,
                "peak_relative_intensity_percent": (
                    100.0 * spatial_peak / maximum_spatial_intensity
                    if maximum_spatial_intensity > 0.0
                    else 0.0
                ),
                "illuminated_pixel_count": illuminated_count,
                "detector_pixel_count": pixel_count,
                "illuminated_pixel_percent": 100.0 * illuminated_count / pixel_count,
                "maximum_pixel_flux": max(raw_flux, default=0.0),
                "maximum_spatial_intensity": spatial_peak,
                "mean_positive_pixel_flux": (
                    total_flux / illuminated_count if illuminated_count else 0.0
                ),
            }
        )
        samples.append(sample)

    if maximum_index >= 0:
        field_index, within_field = divmod(maximum_index, pixel_count)
        y_index, x_index = divmod(within_field, cube.pixels_x)
        maximum_field = fields[field_index]
        x_centers = _pixel_centers(cube.half_width_x_mm, cube.pixels_x)
        y_centers = _pixel_centers(cube.half_width_y_mm, cube.pixels_y)
        maximum_position = {
            "field_index": field_index,
            "source_label": maximum_field["source_label"],
            "fov_x_deg": maximum_field["fov_x_deg"],
            "fov_y_deg": maximum_field["fov_y_deg"],
            "pixel_x_index": x_index,
            "pixel_y_index": y_index,
            "pixel_x_mm": x_centers[x_index],
            "pixel_y_mm": y_centers[y_index],
            "intensity": maximum_spatial_intensity,
        }

    default_qualifying = [
        sample
        for sample in samples
        if sample["total_flux"] > 0.0
        and sample["peak_relative_intensity_percent"] >= DEFAULT_THRESHOLD_PERCENT
    ]
    return {
        "fields": fields,
        "samples": samples,
        "spatial_intensity": spatial_intensity,
        "spatial_window_pixels": window_pixels,
        "maximum_spatial_intensity": maximum_spatial_intensity,
        "maximum_raw_flux": maximum_raw_flux,
        "maximum_position": maximum_position,
        "positive_hit_count": positive_hit_count,
        "default_qualifying": default_qualifying,
        "incidence_angle": _incidence_payload(incidence_reference, fields),
    }


def _report_payload(cube, analysis, files, *, include_intensity):
    x_centers = _pixel_centers(cube.half_width_x_mm, cube.pixels_x)
    y_centers = _pixel_centers(cube.half_width_y_mm, cube.pixels_y)
    x_edges = _pixel_edges(x_centers)
    y_edges = _pixel_edges(y_centers)
    payload = {
        "schema": SCHEMA,
        "schema_version": SCHEMA_VERSION,
        "title": f"{REPORT_TITLE} — {cube.detector_label} detector",
        "detector": {
            "label": cube.detector_label,
            "pixels_x": cube.pixels_x,
            "pixels_y": cube.pixels_y,
            "pixel_count": cube.pixels_x * cube.pixels_y,
            "x_bounds_mm": [x_edges[0], x_edges[-1]],
            "y_bounds_mm": [y_edges[0], y_edges[-1]],
        },
        "angle_definition": {
            "name": "sampled_nominal_projector_fov",
            "components": ["fov_x_deg", "fov_y_deg"],
            "unit": "degree",
            "interpolation_used": False,
            "individual_ray_incidence_angles_available": False,
            "description": (
                "Angles are the independently traced nominal projector FOV samples. "
                "The exported detector cube does not contain each ray's arrival direction."
            ),
        },
        "incidence_angle": analysis["incidence_angle"],
        "quantity": {
            "name": "local_mean_eyebox_detector_flux_by_sampled_angle_and_position",
            "unit": DETECTOR_FLUX_UNIT,
            "relative_reference": (
                "maximum local mean across all sampled angles and eyebox positions"
            ),
            "threshold_comparison": (
                "positive local mean and local mean / global maximum >= threshold"
            ),
            "spatial_estimator": "clipped square-neighborhood arithmetic mean",
            "spatial_window_pixels": analysis["spatial_window_pixels"],
            "spatial_window_fraction_of_short_detector_axis": SPATIAL_WINDOW_FRACTION,
        },
        "threshold": {
            "default_percent": DEFAULT_THRESHOLD_PERCENT,
            "step_percent": THRESHOLD_STEP_PERCENT,
            "minimum_percent": 0,
            "maximum_percent": 100,
        },
        "summary": {
            "sample_count": len(analysis["samples"]),
            "angles_with_positive_flux": sum(
                sample["total_flux"] > 0.0 for sample in analysis["samples"]
            ),
            "maximum_spatial_intensity": analysis["maximum_spatial_intensity"],
            "maximum_raw_pixel_flux": analysis["maximum_raw_flux"],
            "maximum_intensity_position": analysis["maximum_position"],
            "positive_hit_count": analysis["positive_hit_count"],
            "default_qualifying_angle_count": len(analysis["default_qualifying"]),
            "default_qualifying_field_indices": [
                sample["field_index"] for sample in analysis["default_qualifying"]
            ],
        },
        "pixel_x_center_mm": x_centers,
        "pixel_y_center_mm": y_centers,
        "pixel_x_edges_mm": x_edges,
        "pixel_y_edges_mm": y_edges,
        "samples": analysis["samples"],
        "intensity": {
            "shape": list(cube.shape),
            "axes": ["field", "pixel_y", "pixel_x"],
            "dtype": "float64",
            "byte_order": "little",
            "encoding": "base64" if include_intensity else "derived_from_position_space_cube",
        },
        "source_flux": {
            "shape": list(cube.shape),
            "axes": ["field", "pixel_y", "pixel_x"],
            "encoding": "source_position_space_npz",
        },
        "files": dict(files),
    }
    if include_intensity:
        payload["intensity"]["data_base64"] = _little_endian_base64(
            analysis["spatial_intensity"]
        )
    return payload


def _field_records(sources):
    fields = []
    seen = set()
    for field_index, source in enumerate(sources):
        angles = _fov_angles_deg(source)
        if angles is None or angles in seen:
            raise ValueError("Eyebox hit-angle fields must have unique FOV angle pairs.")
        seen.add(angles)
        fields.append(
            {
                "field_index": field_index,
                "source_label": _source_label(source),
                "source_object_index": source.get("index"),
                "fov_x_deg": angles[0],
                "fov_y_deg": angles[1],
            }
        )
    x_values = {field["fov_x_deg"] for field in fields}
    y_values = {field["fov_y_deg"] for field in fields}
    if len(x_values) * len(y_values) != len(fields):
        raise ValueError("Eyebox hit-angle fields must form a complete rectangular grid.")
    return fields


def _incidence_payload(reference, fields):
    if reference is None:
        return {
            "available": False,
            "name": "incidence_angle_to_eyebox_normal",
            "unit": "degree",
            "individual_ray_incidence_angles_available": False,
            "reason": (
                "The position-space and native detector files contain flux, "
                "but no incoming-ray directions."
            ),
        }
    values = [float(value) for value in reference.get("values_by_field_deg", [])]
    if len(values) != len(fields) or any(
        not math.isfinite(value) or not 0.0 <= value <= 90.0 for value in values
    ):
        raise ValueError("Nominal incidence reference must contain one 0–90° value per field.")
    return {
        "available": True,
        "name": "nominal_intended_path_incidence_angle_to_eyebox_normal",
        "unit": "degree",
        "representation": "constant_per_sampled_field",
        "spatial_statistic": "local-intensity-weighted mean across sampled fields",
        "normal_world": list(reference.get("normal_world", [])),
        "values_by_field_deg": values,
        "minimum_deg": min(values),
        "maximum_deg": max(values),
        "individual_ray_incidence_angles_available": False,
        "provenance": dict(reference.get("provenance", {})),
    }


def _spatial_window_size(pixels_y, pixels_x, detector_fraction):
    size = max(1, round(min(pixels_y, pixels_x) * detector_fraction))
    if size % 2 == 0:
        size += 1
    maximum = min(pixels_y, pixels_x)
    if size > maximum:
        size = maximum if maximum % 2 == 1 else maximum - 1
    return max(1, size)


def _local_mean_field(values, pixels_y, pixels_x, window_pixels):
    """Compute clipped square-neighborhood means with one integral image."""
    radius = window_pixels // 2
    stride = pixels_x + 1
    integral = [0.0] * ((pixels_y + 1) * stride)
    for y_index in range(pixels_y):
        row_sum = 0.0
        source_offset = y_index * pixels_x
        integral_offset = (y_index + 1) * stride
        previous_offset = y_index * stride
        for x_index in range(pixels_x):
            row_sum += values[source_offset + x_index]
            integral[integral_offset + x_index + 1] = (
                integral[previous_offset + x_index + 1] + row_sum
            )

    means = array("d")
    for y_index in range(pixels_y):
        y0 = max(0, y_index - radius)
        y1 = min(pixels_y, y_index + radius + 1)
        for x_index in range(pixels_x):
            x0 = max(0, x_index - radius)
            x1 = min(pixels_x, x_index + radius + 1)
            total = (
                integral[y1 * stride + x1]
                - integral[y0 * stride + x1]
                - integral[y1 * stride + x0]
                + integral[y0 * stride + x0]
            )
            means.append(total / ((y1 - y0) * (x1 - x0)))
    return means


def _pixel_edges(centers):
    if len(centers) == 1:
        return [centers[0] - 0.5, centers[0] + 0.5]
    midpoints = [
        (centers[index] + centers[index + 1]) / 2.0
        for index in range(len(centers) - 1)
    ]
    return [
        centers[0] - (midpoints[0] - centers[0]),
        *midpoints,
        centers[-1] + (centers[-1] - midpoints[-1]),
    ]


def _little_endian_base64(values):
    encoded_values = array("d", values)
    if sys.byteorder != "little":
        encoded_values.byteswap()
    return base64.b64encode(encoded_values.tobytes()).decode("ascii")


def _write_angle_csv(path, samples):
    columns = (
        "field_index",
        "source_label",
        "source_object_index",
        "source_sweep_power",
        "fov_x_deg",
        "fov_y_deg",
        "total_flux",
        "peak_relative_intensity_percent",
        "illuminated_pixel_count",
        "detector_pixel_count",
        "illuminated_pixel_percent",
        "maximum_pixel_flux",
        "maximum_spatial_intensity",
        "mean_positive_pixel_flux",
    )
    with Path(path).open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(samples)


def _relative_link(path, base):
    return Path(os.path.relpath(Path(path), Path(base))).as_posix()


__all__ = [
    "DEFAULT_THRESHOLD_PERCENT",
    "REPORT_NAME",
    "REPORT_TITLE",
    "SPATIAL_WINDOW_FRACTION",
    "THRESHOLD_STEP_PERCENT",
    "write_zemax_eyebox_hit_angle_report",
]
