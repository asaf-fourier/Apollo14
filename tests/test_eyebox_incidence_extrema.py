from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import numpy as np
import pytest

from apollo14.eyebox_hit_angles import (
    EyeboxHitAngleAnalysis,
    NominalIncidenceAngleReference,
)
from apollo14.eyebox_incidence_extrema import (
    incidence_extrema_by_cell,
    write_eyebox_incidence_extrema_report,
)
from apollo14.eyebox_incidence_geometry import (
    incidence_reference_from_prescription,
)
from apollo14.eyebox_overlap import PositionSpaceData
from examples.analyze_eyebox_incidence_extrema import _register_with_local_index


def _analysis(tmp_path: Path) -> EyeboxHitAngleAnalysis:
    flux = np.array(
        [
            [[10.0, 2.0], [0.0, 7.0]],
            [[8.0, 6.0], [4.0, 0.0]],
            [[6.0, 9.0], [3.0, 8.0]],
        ],
        dtype=np.float64,
    )
    data = PositionSpaceData(
        flux=flux,
        pixel_x_center_mm=np.array([-0.5, 0.5]),
        pixel_y_center_mm=np.array([-0.5, 0.5]),
        metadata={
            "detector": {"label": "eyebox"},
            "quantity": {"unit": "source-power units per pixel"},
            "fields": [
                {
                    "field_index": index,
                    "source_label": f"field_{index}",
                    "source_object_index": 10 + index,
                    "source_sweep_power": 1.0,
                    "fov_angles_deg": [float(index), 0.0],
                }
                for index in range(3)
            ],
        },
        npz_path=tmp_path / "out" / "eyebox" / "position_space.npz",
        metadata_path=tmp_path / "out" / "eyebox" / "position_space.json",
    )
    return EyeboxHitAngleAnalysis.from_position_space(
        data,
        incidence_reference=NominalIncidenceAngleReference(
            values_deg=(5.0, 10.0, 20.0),
            normal_world=(0.0, 0.0, -1.0),
            provenance={"kind": "test"},
            local_x_deg=(-2.0, 0.0, 2.0),
            local_y_deg=(-1.0, 0.0, 1.0),
            local_x_world=(1.0, 0.0, 0.0),
            local_y_world=(0.0, -1.0, 0.0),
        ),
    )


def test_cell_extrema_use_only_fields_passing_threshold_at_that_cell(tmp_path):
    analysis = _analysis(tmp_path)

    result = incidence_extrema_by_cell(analysis, 50)

    assert result.threshold_intensity == pytest.approx(5.0)
    assert result.qualifying_field_count.tolist() == [[3, 2], [0, 2]]
    assert result.minimum_deg[0].tolist() == pytest.approx([5.0, 10.0])
    assert result.maximum_deg[0].tolist() == pytest.approx([20.0, 20.0])
    assert np.isnan(result.minimum_deg[1, 0])
    assert np.isnan(result.maximum_deg[1, 0])
    assert result.minimum_deg[1, 1] == pytest.approx(5.0)
    assert result.maximum_deg[1, 1] == pytest.approx(20.0)

    result = incidence_extrema_by_cell(analysis, 80)
    assert result.qualifying_field_count.tolist() == [[2, 1], [0, 1]]
    assert result.minimum_deg[0].tolist() == pytest.approx([5.0, 20.0])
    assert result.maximum_deg[0].tolist() == pytest.approx([10.0, 20.0])

    result = incidence_extrema_by_cell(analysis, 0)
    assert result.qualifying_field_count[1, 0] == 2
    assert result.minimum_deg[1, 0] == pytest.approx(10.0)
    assert result.maximum_deg[1, 0] == pytest.approx(20.0)


def test_extrema_report_embeds_exact_intensity_and_interactive_maps(tmp_path):
    analysis = _analysis(tmp_path)
    output = tmp_path / "out" / "reports" / "eyebox_incidence_extrema"

    paths = write_eyebox_incidence_extrema_report(analysis, output)

    page = paths["html"].read_text(encoding="utf-8")
    assert 'id="minimumMap"' in page
    assert 'id="maximumMap"' in page
    assert 'id="spanMap"' in page
    assert 'id="totalAngularMap"' in page
    assert 'id="cellAngularMap"' in page
    assert "maximum[pixelIndex]-minimum[pixelIndex]" in page
    assert 'id="intensityUnits"' in page
    assert "Relative (%)" in page
    assert "Absolute local mean flux" in page
    assert "configureThresholdControl" in page
    assert "currentColorMinimum=coverage.cells?lowest" in page
    assert "currentSpanColorMaximum=coverage.cells?largestSpan" in page
    assert "totalAngularIntensity[angularBin]+=value" in page
    assert "selectedCellAngularDistribution" in page
    assert "drawAngularHeatmap" in page
    assert "angularBoundaryPercentages=Object.freeze([10,25,50,75,90])" in page
    assert "drawAngularBoundingPolygons" in page
    assert "angularBoundaryHull" in page
    assert "context.setLineDash([7,5])" in page
    assert "currentExtrema.totalAngularIntensity,true" in page
    assert "Bounding polygons enclose angular bins" in page
    assert "How to read the angles" in page
    assert "Lowest, highest, and difference" in page
    assert "Zero degrees is perpendicular" in page
    assert 'id="angularNote"' in page
    assert "context.fillText(angularXLabel" in page
    assert "context.fillText(angularYLabel" in page
    assert 'id="threshold" type="range" min="0" max="100" step="5" value="50"' in page
    assert '<div class="pinned-top">' in page
    assert 'class="card threshold-card"' in page
    assert ".pinned-top {" in page
    assert "position: sticky" in page
    assert "calculateExtrema" in page
    assert "value<=0||value+1e-20<threshold" in page
    match = re.search(
        r'<script id="reportData" type="application/json">(.*?)</script>',
        page,
        flags=re.DOTALL,
    )
    assert match is not None
    browser_payload = json.loads(match.group(1))
    decoded = np.frombuffer(
        base64.b64decode(browser_payload["intensity"]["data_base64"]),
        dtype="<f8",
    )
    assert np.array_equal(decoded.reshape(analysis.response.shape), analysis.spatial_intensity)

    report = json.loads(paths["json"].read_text(encoding="utf-8"))
    assert report["schema"] == "apollo14.eyebox_incidence_extrema"
    assert report["summary"]["default_populated_cell_count"] == 3
    assert report["summary"]["default_maximum_fields_per_cell"] == 3
    assert report["summary"]["default_selected_cell"] == {
        "pixel_x_index": 0,
        "pixel_y_index": 0,
        "pixel_x_mm": -0.5,
        "pixel_y_mm": -0.5,
        "qualifying_field_count": 3,
        "selection": "maximum qualifying-field coverage at the default threshold",
    }
    assert report["extrema_definition"]["span"].startswith("maximum minus minimum")
    assert report["extrema_definition"]["interpolation_used"] is False
    assert report["intensity_display"]["available_units"] == [
        "relative_percent",
        "absolute_local_mean_flux",
    ]
    assert report["angular_distribution_2d"] == {
        "bin_width_deg": 1.0,
        "horizontal_coordinate": "eyebox_local_incidence_x",
        "vertical_coordinate": "eyebox_local_incidence_y",
        "component_source": "stored_local_trace_components",
        "weight": "qualifying local mean intensity",
        "total_scope": "all qualifying detector cells and sampled fields",
        "selected_cell_scope": "qualifying sampled fields at one detector cell",
        "relative_normalization": "sum of qualifying intensity in the displayed scope",
        "relation_to_spatial_maps": (
            "Spatial maps use the magnitude of the same incident direction relative "
            "to the eyebox normal; angular maps place its signed detector-local x "
            "component horizontally and y component vertically."
        ),
    }
    assert report["angular_coordinates_2d"]["horizontal_component"] == (
        "detector_local_incidence_x_deg"
    )
    assert report["angular_coordinates_2d"]["vertical_component"] == (
        "detector_local_incidence_y_deg"
    )
    assert report["angular_coordinates_2d"]["horizontal_by_field_deg"] == [-2.0, 0.0, 2.0]
    assert report["angular_coordinates_2d"]["vertical_by_field_deg"] == [-1.0, 0.0, 1.0]
    assert "data_base64" not in report["intensity"]
    assert "const initialCell=report.summary.default_selected_cell" in page
    assert 'id="selectedAngularTitle"' in page


def test_extrema_report_rejects_projector_angles_as_incidence_components(tmp_path):
    measured = _analysis(tmp_path)
    analysis = EyeboxHitAngleAnalysis(
        response=measured.response,
        source_sweep_powers=measured.source_sweep_powers,
        incidence_reference=NominalIncidenceAngleReference(
            values_deg=(10.0, 11.0, 12.0),
            normal_world=(0.0, 0.0, -1.0),
            provenance={"kind": "existing_scalar_data"},
        ),
    )

    with pytest.raises(ValueError, match="incident direction components"):
        write_eyebox_incidence_extrema_report(
            analysis,
            tmp_path / "out" / "reports" / "scalar_only_extrema",
        )


def test_prescription_geometry_produces_incident_not_projector_angles(tmp_path):
    fields = _analysis(tmp_path).response.fields
    requested_components = ((-2.0, 5.0), (0.0, 10.0), (2.0, 15.0))
    mirror_normal = np.array([0.0, 2.0**-0.5, 2.0**-0.5])
    intended_directions = []
    scalar_angles = []
    for local_x_deg, local_y_deg in requested_components:
        tangent_x = np.tan(np.radians(local_x_deg))
        tangent_y = np.tan(np.radians(local_y_deg))
        normal_projection = 1.0 / np.sqrt(1.0 + tangent_x**2 + tangent_y**2)
        incident = normal_projection * np.array([tangent_x, -tangent_y, 1.0])
        intended = incident - 2.0 * np.dot(incident, mirror_normal) * mirror_normal
        intended_directions.append(intended.tolist())
        scalar_angles.append(np.degrees(np.arccos(normal_projection)))

    reference = NominalIncidenceAngleReference(
        values_deg=tuple(scalar_angles),
        normal_world=(0.0, 0.0, -1.0),
        provenance={"kind": "test_scalar_reference"},
    )
    metadata = {
        "detector": {
            "zemax_local_axes_world": {
                "x": [1.0, 0.0, 0.0],
                "y": [0.0, -1.0, 0.0],
            }
        },
        "fields": [
            {
                "field_index": field.field_index,
                "source_label": field.source_label,
                "intended_direction": intended_directions[field.field_index],
            }
            for field in fields
        ],
    }
    prescription = {
        "objects": [
            {
                "type": "rectangular_volume",
                "comment": "mirror_0",
                "tilt_deg": [-45.0, 0.0, 0.0],
            }
        ]
    }

    derived = incidence_reference_from_prescription(
        reference,
        fields,
        metadata,
        prescription,
        prescription_source="prescription.json",
    )

    assert derived.local_x_deg == pytest.approx([-2.0, 0.0, 2.0])
    assert derived.local_y_deg == pytest.approx([5.0, 10.0, 15.0])
    component_source = derived.provenance["local_incidence_components"]
    assert component_source["kind"] == "exported_prescription_incident_direction"
    assert component_source["zemax_retrace_used"] is False
    assert component_source["maximum_scalar_validation_error_deg"] < 1.0e-12


def test_local_extrema_registration_places_report_after_hit_angles(tmp_path):
    out_directory = tmp_path / "out"
    report_directory = out_directory / "reports" / "eyebox_incidence_extrema"
    report_directory.mkdir(parents=True)
    for name in ("index.html", "report.json"):
        (report_directory / name).write_text(name, encoding="utf-8")
    (out_directory / "position_space_index.json").write_text(
        json.dumps(
            {
                "detectors": [],
                "derived_reports": [
                    {
                        "report_name": "eyebox_hit_angles",
                        "title": "Hit intensity",
                        "html": "reports/eyebox_hit_angles/index.html",
                    },
                    {
                        "report_name": "eyebox_field_overlap",
                        "title": "Overlap",
                        "html": "reports/eyebox_field_overlap/index.html",
                    },
                ],
            }
        ),
        encoding="utf-8",
    )

    index_path = _register_with_local_index(
        out_directory,
        report_directory,
        "eyebox",
    )

    assert index_path == out_directory / "position_space_index.json"
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    assert [report["report_name"] for report in payload["derived_reports"]] == [
        "eyebox_hit_angles",
        "eyebox_incidence_extrema",
        "eyebox_field_overlap",
    ]
    page = index_path.with_suffix(".html").read_text(encoding="utf-8")
    assert 'href="reports/eyebox_incidence_extrema/index.html"' in page
    assert "Incidence-angle range by eyebox position" in page
