"""Build the local aggregate eyebox hit-angle report.

Example:

    python examples/analyze_eyebox_hit_angles.py \
        examples/reports/export_perseus_zemax/2026-10-29_09-14-16/out/eyebox/position_space.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apollo14.export.zemax.reporting.position_space_index import write_position_space_index
from apollo14.eyebox_hit_angles import (
    REPORT_NAME,
    EyeboxHitAngleAnalysis,
    load_nominal_incidence_angle_reference,
    write_eyebox_hit_angle_report,
)
from apollo14.eyebox_overlap import load_position_space


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sum all stored eyebox-pixel flux for each sampled projector angle "
            "and write an interactive relative-intensity threshold report."
        )
    )
    parser.add_argument("position_space_npz", type=Path)
    parser.add_argument(
        "--metadata",
        type=Path,
        help="Optional position_space.json path; defaults to the sibling file.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=f"Defaults to <out>/reports/{REPORT_NAME}.",
    )
    parser.add_argument(
        "--incidence-angles",
        type=Path,
        help=(
            "Optional nominal intended-path incidence-angle JSON. Defaults to "
            "nominal_incidence_angles.json beside the position-space NPZ when present."
        ),
    )
    parser.add_argument(
        "--no-register-index",
        action="store_true",
        help="Do not add the local page to the sibling report index.",
    )
    return parser.parse_args()


def _default_output_directory(npz_path: Path) -> Path:
    return npz_path.resolve().parent.parent / "reports" / REPORT_NAME


def _incidence_angle_path(npz_path: Path, configured_path: Path | None) -> Path | None:
    if configured_path is not None:
        return configured_path.resolve()
    candidate = npz_path.resolve().with_name("nominal_incidence_angles.json")
    return candidate if candidate.is_file() else None


def _register_with_local_index(
    out_directory: Path,
    report_directory: Path,
    detector_label: str,
) -> Path | None:
    """Add or replace the development page in an existing local report index."""
    index_path = out_directory / "position_space_index.json"
    if not index_path.is_file():
        return None
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    detector_reports = payload.get("detectors")
    derived_reports = payload.get("derived_reports", [])
    if not isinstance(detector_reports, list):
        raise ValueError("position_space_index.json has no detector report list.")
    if not isinstance(derived_reports, list) or any(
        not isinstance(report, dict) for report in derived_reports
    ):
        raise ValueError("position_space_index.json has an invalid derived report list.")

    try:
        html_path = (report_directory / "index.html").relative_to(out_directory).as_posix()
        json_path = (report_directory / "report.json").relative_to(out_directory).as_posix()
        csv_path = (report_directory / "angle_hits.csv").relative_to(out_directory).as_posix()
    except ValueError:
        return None
    record = {
        "report_name": REPORT_NAME,
        "title": "Projector angles that hit the eyebox",
        "detail": (
            "Continuous eyebox hit intensity · incidence angle to the eyebox normal"
        ),
        "detector_label": detector_label,
        "html": html_path,
        "json": json_path,
        "csv": csv_path,
    }
    derived_reports = [
        report for report in derived_reports if report.get("report_name") != REPORT_NAME
    ]
    insertion_index = next(
        (
            index + 1
            for index, report in enumerate(derived_reports)
            if report.get("report_name") == "zemax_eyebox_report_angular_response"
        ),
        len(derived_reports),
    )
    derived_reports.insert(insertion_index, record)
    return write_position_space_index(
        out_directory,
        detector_reports,
        native_opticstudio=payload.get("native_opticstudio"),
        derived_reports=derived_reports,
    )


def main() -> None:
    arguments = _arguments()
    position_space = load_position_space(arguments.position_space_npz, arguments.metadata)
    incidence_path = _incidence_angle_path(
        position_space.npz_path, arguments.incidence_angles
    )
    analysis = EyeboxHitAngleAnalysis.from_position_space(position_space)
    if incidence_path is not None:
        incidence_reference = load_nominal_incidence_angle_reference(
            incidence_path, analysis.response.fields
        )
        analysis = EyeboxHitAngleAnalysis.from_position_space(
            position_space,
            incidence_reference=incidence_reference,
        )
    output_directory = arguments.output_dir or _default_output_directory(position_space.npz_path)
    paths = write_eyebox_hit_angle_report(
        analysis,
        output_directory,
        source_npz_path=position_space.npz_path,
        source_metadata_path=position_space.metadata_path,
        source_incidence_path=incidence_path,
    )
    print(f"Wrote local eyebox hit-angle report: {paths['html']}")
    print(f"Wrote exact all-angle CSV: {paths['csv']}")

    if not arguments.no_register_index:
        out_directory = position_space.npz_path.resolve().parent.parent
        index_path = _register_with_local_index(
            out_directory,
            Path(output_directory).resolve(),
            analysis.response.detector_label,
        )
        if index_path is not None:
            print(f"Registered local report in: {index_path.with_suffix('.html')}")


if __name__ == "__main__":
    main()
