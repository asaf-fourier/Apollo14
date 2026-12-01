"""Build a local per-pixel sampled-projector-angle report.

Example:

    python examples/analyze_pixel_angular_response.py \
        examples/reports/export_perseus_zemax/2026-10-22_09-19-08/out/eyebox/position_space.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apollo14.export.zemax.reporting.position_space_index import write_position_space_index
from apollo14.eyebox_overlap import load_position_space
from apollo14.pixel_angular_response import (
    PixelAngularResponse,
    write_pixel_angular_response_report,
)

REPORT_NAME = "eyebox_pixel_angular_response"


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Select any detector pixel and inspect its exact stored flux for every "
            "sampled nominal projector FOV angle."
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
        help="Defaults to <out>/reports/eyebox_pixel_angular_response.",
    )
    parser.add_argument(
        "--no-register-index",
        action="store_true",
        help="Do not add the local report to a sibling position_space_index.",
    )
    return parser.parse_args()


def _default_output_directory(npz_path: Path) -> Path:
    return npz_path.resolve().parent.parent / "reports" / REPORT_NAME


def _register_with_local_index(
    out_directory: Path,
    report_directory: Path,
    detector_label: str,
) -> Path | None:
    """Add or replace this development report in an existing local index."""
    index_path = out_directory / "position_space_index.json"
    if not index_path.is_file():
        return None
    payload = json.loads(index_path.read_text(encoding="utf-8"))
    reports = payload.get("detectors")
    if not isinstance(reports, list):
        raise ValueError("position_space_index.json has no detector report list.")
    derived_reports = payload.get("derived_reports", [])
    if not isinstance(derived_reports, list):
        raise ValueError("position_space_index.json derived_reports must be a list.")
    if any(not isinstance(report, dict) for report in derived_reports):
        raise ValueError("position_space_index.json contains an invalid derived report.")
    derived_reports = [
        report for report in derived_reports if report.get("report_name") != REPORT_NAME
    ]
    try:
        report_html = (report_directory / "index.html").relative_to(out_directory).as_posix()
        report_json = (report_directory / "report.json").relative_to(out_directory).as_posix()
    except ValueError:
        return None
    derived_reports.append(
        {
            "report_name": REPORT_NAME,
            "title": "Sampled projector angles by detector pixel",
            "detail": "Select one detector pixel; view exact flux for every sampled FOV angle",
            "detector_label": detector_label,
            "html": report_html,
            "json": report_json,
        }
    )
    return write_position_space_index(
        out_directory,
        reports,
        native_opticstudio=payload.get("native_opticstudio"),
        derived_reports=derived_reports,
    )


def main() -> None:
    arguments = _arguments()
    position_space = load_position_space(arguments.position_space_npz, arguments.metadata)
    response = PixelAngularResponse.from_position_space(position_space)
    output_directory = arguments.output_dir or _default_output_directory(position_space.npz_path)
    paths = write_pixel_angular_response_report(
        response,
        output_directory,
        source_npz_path=position_space.npz_path,
        source_metadata_path=position_space.metadata_path,
    )
    print(f"Wrote local pixel angular-response report: {paths['html']}")
    print(f"Wrote report metadata: {paths['json']}")

    if not arguments.no_register_index:
        out_directory = position_space.npz_path.resolve().parent.parent
        index_path = _register_with_local_index(
            out_directory,
            Path(output_directory).resolve(),
            response.detector_label,
        )
        if index_path is not None:
            print(f"Registered local report in: {index_path.with_suffix('.html')}")


if __name__ == "__main__":
    main()
