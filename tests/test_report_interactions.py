"""Execute the numeric browser helpers without requiring a browser package."""

import json
import shutil
import subprocess

import pytest

from apollo14.export.zemax.reporting.report_interactions import SCRIPT, json_for_script


def _evaluate(expression):
    node = shutil.which("node")
    if node is None:
        pytest.skip("Node is required to execute the report's JavaScript helpers")
    completed = subprocess.run(
        [node, "-e", SCRIPT + f"\nconsole.log(JSON.stringify({expression}));"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    return json.loads(completed.stdout)


@pytest.mark.parametrize(
    ("choices", "expected"),
    [
        ([{"value": "all", "coordinates": None}, {"value": 7, "coordinates": [0, 0]}], 7),
        ([{"value": 3, "coordinates": [0, 10]}, {"value": 9, "coordinates": [2, 1]}], 9),
        ([{"value": 8, "coordinates": [-1, 0]}, {"value": 2, "coordinates": [1, 0]}], 8),
        ([{"value": 4, "coordinates": [0, 0.1]}, {"value": 5, "coordinates": [0, 0]}], 5),
        ([{"value": 4, "coordinates": [None, None]}], None),
        ([{"value": 4, "coordinates": ["", False]}], None),
        ([], None),
    ],
)
def test_zero_uses_nearest_available_coordinates_and_preserves_option_value(choices, expected):
    choice = _evaluate(f"ReportPlots.nearestZero({json.dumps(choices)})")
    assert (choice["value"] if choice else None) == expected


@pytest.mark.parametrize(
    ("matrix", "expected"),
    [
        ("[[0, 3, 9], [0, 6, 12]]", [4, 6]),
        ("[[0, 0], [0, 0]]", [0, 0]),
        ("[[null, 0, NaN], [null, 4, 6]]", [0, 5]),
        ("[[null, NaN], [0, null]]", [None, 0]),
        ("[[7], [0], [-2]]", [7, 0, -2]),
        ("[new Float64Array([-4, 2]), new Float64Array([0, 6])]", [-1, 3]),
        ("[[7]]", [7]),
        ("[]", []),
    ],
)
def test_browser_mean_averages_x_at_each_fixed_y(matrix, expected):
    assert _evaluate(f"ReportPlots.meanOverX({matrix})") == expected


@pytest.mark.parametrize(
    ("profiles", "expected"),
    [
        ([[0, 2, 4], [6, 4, 0]], [3, 3, 2]),
        ([[None, 0], [None, 4]], [None, 2]),
        ([[1, 2, 3]], [1, 2, 3]),
        ([], []),
    ],
)
def test_field_profile_average_combines_fields_at_matching_y(profiles, expected):
    assert _evaluate(f"ReportPlots.averageProfiles({json.dumps(profiles)})") == expected


def test_embedded_report_data_preserves_html_like_labels_and_missing_samples():
    data = {
        "label": '</script><script><!-- "field" -->',
        "units": "μm < mm",
        "values": [[0.0, None, 3.0]],
    }
    encoded = json_for_script(data)

    assert "<" not in encoded
    assert json.loads(encoded) == data
    # The same payload is used in script assignments and application/json tags.
    assert _evaluate(encoded) == data
    assert _evaluate(f"JSON.parse({json.dumps(encoded)})") == data


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf")])
def test_embedded_report_data_rejects_non_json_numeric_values(value):
    with pytest.raises(ValueError, match="Out of range float values"):
        json_for_script({"values": [value]})
