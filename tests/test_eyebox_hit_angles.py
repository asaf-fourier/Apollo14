from __future__ import annotations

import base64
import csv
import json
import re
from pathlib import Path

import numpy as np
import pytest

from apollo14.export.zemax.reporting.zemax_eyebox_hit_angles import (
    _local_mean_field,
)
from apollo14.eyebox_hit_angles import (
    INCIDENCE_REFERENCE_SCHEMA,
    INCIDENCE_REFERENCE_SCHEMA_VERSION,
    EyeboxHitAngleAnalysis,
    NominalIncidenceAngleReference,
    _local_mean_cube,
    load_nominal_incidence_angle_reference,
    write_eyebox_hit_angle_report,
)
from apollo14.eyebox_overlap import PositionSpaceData
from examples.analyze_eyebox_hit_angles import _register_with_local_index


def _position_space_data(tmp_path: Path) -> PositionSpaceData:
    flux = np.array(
        [
            [[1.0, 2.0], [0.0, 0.0]],
            [[2.0, 2.0], [2.0, 0.0]],
            [[1.0, 1.0], [1.0, 0.0]],
            [[0.0, 0.0], [0.0, 0.0]],
        ],
        dtype=np.float64,
    )
    metadata = {
        "detector": {"label": "eyebox"},
        "quantity": {"unit": "source-power units per pixel"},
        "fields": [
            {
                "field_index": 0,
                "source_label": "lower_left",
                "source_object_index": 10,
                "source_sweep_power": 1.0,
                "fov_angles_deg": [-1.0, -2.0],
            },
            {
                "field_index": 1,
                "source_label": "lower_right",
                "source_object_index": 11,
                "source_sweep_power": 1.0,
                "fov_angles_deg": [1.0, -2.0],
            },
            {
                "field_index": 2,
                "source_label": "upper_left",
                "source_object_index": 12,
                "source_sweep_power": 1.0,
                "fov_angles_deg": [-1.0, 2.0],
            },
            {
                "field_index": 3,
                "source_label": "upper_right",
                "source_object_index": 13,
                "source_sweep_power": 1.0,
                "fov_angles_deg": [1.0, 2.0],
            },
        ],
    }
    npz_path = tmp_path / "out" / "eyebox" / "position_space.npz"
    metadata_path = npz_path.with_suffix(".json")
    npz_path.parent.mkdir(parents=True)
    npz_path.write_bytes(b"source fixture")
    metadata_path.write_text("{}", encoding="utf-8")
    return PositionSpaceData(
        flux=flux,
        pixel_x_center_mm=np.array([-0.5, 0.5]),
        pixel_y_center_mm=np.array([-0.5, 0.5]),
        metadata=metadata,
        npz_path=npz_path,
        metadata_path=metadata_path,
    )


def _incidence_reference() -> NominalIncidenceAngleReference:
    return NominalIncidenceAngleReference(
        values_deg=(5.0, 10.0, 15.0, 20.0),
        normal_world=(0.0, 0.0, -2.0),
        provenance={"kind": "test_nominal_trace"},
    )


def test_analysis_accumulates_every_positive_pixel_and_uses_global_spatial_maximum(tmp_path):
    analysis = EyeboxHitAngleAnalysis.from_position_space(_position_space_data(tmp_path))

    assert [sample.total_flux for sample in analysis.samples] == pytest.approx([3.0, 6.0, 3.0, 0.0])
    assert [sample.peak_relative_intensity_percent for sample in analysis.samples] == pytest.approx(
        [100.0, 100.0, 50.0, 0.0]
    )
    assert [sample.illuminated_pixel_count for sample in analysis.samples] == [2, 3, 3, 0]
    assert [sample.illuminated_pixel_percent for sample in analysis.samples] == pytest.approx(
        [50.0, 75.0, 75.0, 0.0]
    )
    assert [sample.field.field_index for sample in analysis.qualifying_samples(50)] == [0, 1, 2]
    assert [sample.field.field_index for sample in analysis.qualifying_samples(75)] == [0, 1]
    with pytest.raises(ValueError, match="between 0 and 100"):
        analysis.qualifying_samples(105)

    payload = analysis.report_payload()
    assert payload["angle_definition"]["individual_ray_incidence_angles_available"] is False
    assert payload["angle_definition"]["interpolation_used"] is False
    assert payload["summary"] == {
        "sample_count": 4,
        "angles_with_positive_flux": 3,
        "maximum_spatial_intensity": 2.0,
        "maximum_raw_pixel_flux": 2.0,
        "maximum_intensity_position": {
            "field_index": 0,
            "source_label": "lower_left",
            "fov_x_deg": -1.0,
            "fov_y_deg": -2.0,
            "pixel_x_index": 1,
            "pixel_y_index": 0,
            "pixel_x_mm": 0.5,
            "pixel_y_mm": -0.5,
            "intensity": 2.0,
        },
        "positive_hit_count": 8,
        "default_qualifying_angle_count": 3,
        "default_qualifying_field_indices": [0, 1, 2],
    }


def test_spatial_intensity_uses_a_resolution_scaled_local_mean(tmp_path):
    pixels = 40
    flux = np.zeros((1, pixels, pixels), dtype=np.float64)
    flux[0, 20, 20] = 9.0
    data = PositionSpaceData(
        flux=flux,
        pixel_x_center_mm=np.linspace(-1.95, 1.95, pixels),
        pixel_y_center_mm=np.linspace(-1.95, 1.95, pixels),
        metadata={
            "detector": {"label": "eyebox"},
            "quantity": {"unit": "source-power units per pixel"},
            "fields": [
                {
                    "field_index": 0,
                    "source_label": "center",
                    "source_object_index": 10,
                    "source_sweep_power": 1.0,
                    "fov_angles_deg": [0.0, 0.0],
                }
            ],
        },
        npz_path=tmp_path / "position_space.npz",
        metadata_path=None,
    )

    analysis = EyeboxHitAngleAnalysis.from_position_space(data)

    assert analysis.spatial_window_pixels == 3
    assert analysis.maximum_spatial_intensity == pytest.approx(1.0)
    assert analysis.spatial_intensity[0, 20, 20] == pytest.approx(1.0)
    assert analysis.samples[0].maximum_pixel_flux == pytest.approx(9.0)
    assert analysis.samples[0].maximum_spatial_intensity == pytest.approx(1.0)


def test_portable_local_mean_matches_local_numpy_calculation():
    """The dependency-free Zemax report must use the same edge handling."""
    flux = np.random.default_rng(4).random((2, 7, 9))

    portable = np.array(
        [
            _local_mean_field(field.ravel().tolist(), 7, 9, 3)
            for field in flux
        ]
    ).reshape(flux.shape)

    assert portable == pytest.approx(_local_mean_cube(flux, 3), rel=1e-13, abs=1e-13)


def test_report_writes_interactive_threshold_page_exact_data_and_csv(tmp_path):
    data = _position_space_data(tmp_path)
    analysis = EyeboxHitAngleAnalysis.from_position_space(
        data,
        incidence_reference=_incidence_reference(),
    )
    output_directory = tmp_path / "out" / "reports" / "eyebox_hit_angles"
    incidence_path = data.npz_path.with_name("nominal_incidence_angles.json")
    incidence_path.write_text("{}", encoding="utf-8")

    paths = write_eyebox_hit_angle_report(
        analysis,
        output_directory,
        source_npz_path=data.npz_path,
        source_metadata_path=data.metadata_path,
        source_incidence_path=incidence_path,
    )

    page = paths["html"].read_text(encoding="utf-8")
    assert 'id="bottomLine"' not in page
    assert 'id="threshold" type="range" min="0" max="100" step="5" value="50"' in page
    assert "thresholdInput.addEventListener('wheel'" in page
    assert 'id="eyeboxMap"' in page
    assert 'id="incidenceMap"' in page
    assert "Nominal incidence angle to the eyebox normal" in page
    assert "How to read the angles" in page
    assert "Projector FOV x and y" in page
    assert "Zero degrees is perpendicular" in page
    assert "The incidence map shows the intensity-weighted mean" in page
    assert "incidenceStatistics" in page
    assert "Relative (%)" in page
    assert "Absolute local mean flux" in page
    assert "Threshold area by sampled angle" in page
    assert "areaStatistics" in page
    assert "drawContour" in page
    assert "__EYEBOX_HIT_ANGLE_DATA__" not in page

    match = re.search(
        r'<script id="reportData" type="application/json">(.*?)</script>',
        page,
        flags=re.DOTALL,
    )
    assert match is not None
    browser_payload = json.loads(match.group(1))
    decoded = np.frombuffer(
        base64.b64decode(browser_payload["intensity"]["data_base64"]), dtype="<f8"
    )
    assert np.array_equal(decoded.reshape(data.flux.shape), data.flux)
    assert browser_payload["incidence_angle"]["values_by_field_deg"] == [
        5.0,
        10.0,
        15.0,
        20.0,
    ]

    report = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert report["threshold"]["default_percent"] == 50
    assert report["threshold"]["step_percent"] == 5
    assert report["files"]["source_npz"] == "../../eyebox/position_space.npz"
    assert report["files"]["source_incidence_angles"] == (
        "../../eyebox/nominal_incidence_angles.json"
    )
    assert report["incidence_angle"]["normal_world"] == [0.0, 0.0, -1.0]
    assert report["samples"][1]["total_flux"] == 6.0
    assert report["samples"][2]["peak_relative_intensity_percent"] == 50.0
    assert report["quantity"]["spatial_window_pixels"] == 1
    assert report["intensity"]["encoding"] == "derived_from_source_position_space_npz"
    assert "data_base64" not in report["intensity"]

    with paths["csv"].open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 4
    assert rows[0]["source_label"] == "lower_left"
    assert float(rows[2]["peak_relative_intensity_percent"]) == 50.0


def test_nominal_incidence_sidecar_aligns_fields_and_rejects_label_drift(tmp_path):
    analysis = EyeboxHitAngleAnalysis.from_position_space(_position_space_data(tmp_path))
    sidecar_path = tmp_path / "nominal_incidence_angles.json"
    payload = {
        "schema": INCIDENCE_REFERENCE_SCHEMA,
        "schema_version": INCIDENCE_REFERENCE_SCHEMA_VERSION,
        "eyebox_normal_world": [0.0, 0.0, -1.0],
        "eyebox_local_axes_world": {
            "x": [1.0, 0.0, 0.0],
            "y": [0.0, -1.0, 0.0],
            "normal": [0.0, 0.0, -1.0],
        },
        "provenance": {"kind": "test"},
        "samples": [
            {
                "field_index": field.field_index,
                "source_label": field.source_label,
                "incidence_angle_deg": 5.0 + 2.5 * field.field_index,
                "incidence_local_x_deg": -2.0 + field.field_index,
                "incidence_local_y_deg": 1.5 - field.field_index,
            }
            for field in analysis.response.fields
        ],
    }
    sidecar_path.write_text(json.dumps(payload), encoding="utf-8")

    reference = load_nominal_incidence_angle_reference(
        sidecar_path, analysis.response.fields
    )

    assert reference.values_deg == pytest.approx((5.0, 7.5, 10.0, 12.5))
    assert reference.normal_world == pytest.approx((0.0, 0.0, -1.0))
    assert reference.local_x_deg == pytest.approx((-2.0, -1.0, 0.0, 1.0))
    assert reference.local_y_deg == pytest.approx((1.5, 0.5, -0.5, -1.5))
    assert reference.local_x_world == pytest.approx((1.0, 0.0, 0.0))
    assert reference.local_y_world == pytest.approx((0.0, -1.0, 0.0))

    payload["samples"][1]["source_label"] = "wrong_source"
    sidecar_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="source label for field 1"):
        load_nominal_incidence_angle_reference(sidecar_path, analysis.response.fields)


def test_local_report_registration_preserves_index_and_adds_navigation(tmp_path):
    out_directory = tmp_path / "out"
    report_directory = out_directory / "reports" / "eyebox_hit_angles"
    report_directory.mkdir(parents=True)
    for name in ("index.html", "report.json", "angle_hits.csv"):
        (report_directory / name).write_text(name, encoding="utf-8")
    (out_directory / "position_space_index.json").write_text(
        json.dumps(
            {
                "detectors": [
                    {
                        "detector_label": "eyebox",
                        "flux_shape": [4, 2, 2],
                        "html": "eyebox/position_space.html",
                    }
                ],
                "derived_reports": [
                    {
                        "report_name": "zemax_eyebox_report_angular_response",
                        "title": "Existing angular response",
                        "html": "reports/existing.html",
                    }
                ],
            }
        ),
        encoding="utf-8",
    )

    index_path = _register_with_local_index(out_directory, report_directory, "eyebox")

    assert index_path == out_directory / "position_space_index.json"
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    assert [report["report_name"] for report in payload["derived_reports"]] == [
        "zemax_eyebox_report_angular_response",
        "eyebox_hit_angles",
    ]
    page = index_path.with_suffix(".html").read_text(encoding="utf-8")
    assert 'href="reports/eyebox_hit_angles/index.html"' in page
    assert "Projector angles that hit the eyebox" in page
