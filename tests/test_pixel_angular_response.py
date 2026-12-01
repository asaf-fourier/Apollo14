from __future__ import annotations

import base64
import json
import re
from pathlib import Path

import numpy as np
import pytest

from apollo14.eyebox_overlap import PositionSpaceData
from apollo14.pixel_angular_response import (
    PixelAngularResponse,
    write_pixel_angular_response_report,
)


def _position_space_data(tmp_path: Path) -> PositionSpaceData:
    flux = np.arange(4 * 2 * 3, dtype=np.float64).reshape(4, 2, 3) / 7.0
    metadata = {
        "detector": {"label": "eyebox"},
        "quantity": {"unit": "source-power units per pixel"},
        "fields": [
            {
                "field_index": 0,
                "source_label": "lower_left",
                "source_object_index": 10,
                "fov_angles_deg": [-1.0, -2.0],
            },
            {
                "field_index": 1,
                "source_label": "lower_right",
                "source_object_index": 11,
                "fov_angles_deg": [1.0, -2.0],
            },
            {
                "field_index": 2,
                "source_label": "upper_left",
                "source_object_index": 12,
                "fov_angles_deg": [-1.0, 2.0],
            },
            {
                "field_index": 3,
                "source_label": "upper_right",
                "source_object_index": 13,
                "fov_angles_deg": [1.0, 2.0],
            },
        ],
    }
    npz_path = tmp_path / "eyebox" / "position_space.npz"
    metadata_path = npz_path.with_suffix(".json")
    npz_path.parent.mkdir()
    npz_path.write_bytes(b"source fixture")
    metadata_path.write_text("{}")
    return PositionSpaceData(
        flux=flux,
        pixel_x_center_mm=np.array([-1.0, 0.0, 1.0]),
        pixel_y_center_mm=np.array([-0.5, 0.5]),
        metadata=metadata,
        npz_path=npz_path,
        metadata_path=metadata_path,
    )


def test_pixel_response_preserves_field_angle_and_detector_axis_order(tmp_path):
    data = _position_space_data(tmp_path)
    response = PixelAngularResponse.from_position_space(data)

    assert response.shape == (4, 2, 3)
    assert response.fov_x_deg == (-1.0, 1.0)
    assert response.fov_y_deg == (-2.0, 2.0)
    assert response.field_index_by_fov_y_x == ((0, 1), (2, 3))
    samples = response.response_at(y_index=1, x_index=2)
    assert [sample.field.source_label for sample in samples] == [
        "lower_left",
        "lower_right",
        "upper_left",
        "upper_right",
    ]
    assert [sample.flux for sample in samples] == pytest.approx(data.flux[:, 1, 2])


def test_report_embeds_the_exact_float64_cube_and_links_sources(tmp_path):
    data = _position_space_data(tmp_path)
    response = PixelAngularResponse.from_position_space(data)
    output_directory = tmp_path / "reports" / "pixel_angles"

    paths = write_pixel_angular_response_report(
        response,
        output_directory,
        source_npz_path=data.npz_path,
        source_metadata_path=data.metadata_path,
    )

    html = paths["html"].read_text()
    match = re.search(
        r'<script id="reportData" type="application/json">(.*?)</script>',
        html,
        flags=re.DOTALL,
    )
    assert match is not None
    payload = json.loads(match.group(1))
    decoded = np.frombuffer(base64.b64decode(payload["flux"]["data_base64"]), dtype="<f8")
    assert np.array_equal(decoded.reshape(response.shape), data.flux)
    assert payload["quantity"]["interpolation_used"] is False
    assert payload["files"]["source_npz"] == "../../eyebox/position_space.npz"
    assert "__PIXEL_ANGULAR_RESPONSE_DATA__" not in html

    metadata = json.loads(paths["json"].read_text())
    assert metadata["flux"]["encoding"] == "source_position_space_npz"
    assert "data_base64" not in metadata["flux"]


def test_pixel_response_rejects_an_incomplete_fov_grid(tmp_path):
    data = _position_space_data(tmp_path)
    data.metadata["fields"][3]["fov_angles_deg"] = [3.0, 2.0]

    with pytest.raises(ValueError, match="complete rectangular grid"):
        PixelAngularResponse.from_position_space(data)
