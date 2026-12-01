"""Build the local per-cell minimum/maximum eyebox incidence-angle report.

Example:

    python examples/analyze_eyebox_incidence_extrema.py \
        examples/reports/export_perseus_zemax/2026-11-02_12-54-00/out/eyebox/position_space.npz

This is a local development postprocessor.  It is intentionally not called by
the generated Zemax bundle while the report is being reviewed.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from apollo14.export.zemax.reporting.position_space_index import write_position_space_index
from apollo14.eyebox_hit_angles import (
    EyeboxHitAngleAnalysis,
    load_nominal_incidence_angle_reference,
)
from apollo14.eyebox_incidence_extrema import (
    REPORT_NAME,
    REPORT_TITLE,
    write_eyebox_incidence_extrema_report,
)
from apollo14.eyebox_incidence_geometry import (
    incidence_reference_from_prescription,
)
from apollo14.eyebox_overlap import load_position_space
from apollo14.pixel_angular_response import PixelAngularResponse


def _arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Plot the lowest and highest nominal incidence angles reaching each "
            "eyebox cell above an interactive intensity threshold."
        )
    )
    parser.add_argument("position_space_npz", type=Path)
    parser.add_argument(
        "--metadata",
        type=Path,
        help="Optional position_space.json path; defaults to the sibling file.",
    )
    parser.add_argument(
        "--incidence-angles",
        type=Path,
        help=(
            "Nominal incidence-angle JSON; defaults to "
            "nominal_incidence_angles.json beside the position-space NPZ."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=f"Defaults to <out>/reports/{REPORT_NAME}.",
    )
    parser.add_argument(
        "--prescription",
        type=Path,
        help=(
            "Exported prescription JSON used to calculate detector-local incident "
            "direction components. Defaults to prescription.json above out/."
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


def _incidence_angle_path(npz_path: Path, configured_path: Path | None) -> Path:
    candidate = (
        configured_path.resolve()
        if configured_path is not None
        else npz_path.resolve().with_name("nominal_incidence_angles.json")
    )
    if not candidate.is_file():
        raise FileNotFoundError(
            "The incidence-extrema report requires nominal incidence angles: "
            f"{candidate}"
        )
    return candidate


def _prescription_path(npz_path: Path, configured_path: Path | None) -> Path:
    candidate = (
        configured_path.resolve()
        if configured_path is not None
        else npz_path.resolve().parents[2] / "prescription.json"
    )
    if not candidate.is_file():
        raise FileNotFoundError(
            "Detector-local incidence components require the exported prescription: "
            f"{candidate}"
        )
    return candidate


def _register_with_local_index(
    out_directory: Path,
    report_directory: Path,
    detector_label: str,
) -> Path | None:
    """Add or replace the local extrema page after the hit-intensity report."""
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
    except ValueError:
        return None
    record = {
        "report_name": REPORT_NAME,
        "title": REPORT_TITLE,
        "detail": "Lowest and highest nominal incidence angle at each eyebox cell",
        "detector_label": detector_label,
        "html": html_path,
        "json": json_path,
    }
    derived_reports = [
        report for report in derived_reports if report.get("report_name") != REPORT_NAME
    ]
    insertion_index = next(
        (
            index + 1
            for index, report in enumerate(derived_reports)
            if report.get("report_name") == "eyebox_hit_angles"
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
    fields = PixelAngularResponse.from_position_space(position_space).fields
    incidence_path = _incidence_angle_path(
        position_space.npz_path,
        arguments.incidence_angles,
    )
    incidence_reference = load_nominal_incidence_angle_reference(incidence_path, fields)
    prescription_path = None
    if not incidence_reference.has_local_components:
        prescription_path = _prescription_path(
            position_space.npz_path,
            arguments.prescription,
        )
        prescription = json.loads(prescription_path.read_text(encoding="utf-8"))
        incidence_reference = incidence_reference_from_prescription(
            incidence_reference,
            fields,
            position_space.metadata,
            prescription,
            prescription_source=str(prescription_path),
        )
    elif arguments.prescription is not None:
        prescription_path = _prescription_path(
            position_space.npz_path,
            arguments.prescription,
        )
    analysis = EyeboxHitAngleAnalysis.from_position_space(
        position_space,
        incidence_reference=incidence_reference,
    )
    output_directory = (
        arguments.output_dir or _default_output_directory(position_space.npz_path)
    )
    hit_angle_report = (
        position_space.npz_path.resolve().parent.parent
        / "reports"
        / "eyebox_hit_angles"
        / "index.html"
    )
    paths = write_eyebox_incidence_extrema_report(
        analysis,
        output_directory,
        source_npz_path=position_space.npz_path,
        source_metadata_path=position_space.metadata_path,
        source_incidence_path=incidence_path,
        source_prescription_path=prescription_path,
        source_hit_angle_report_path=(
            hit_angle_report if hit_angle_report.is_file() else None
        ),
    )
    print(f"Wrote local eyebox incidence-extrema report: {paths['html']}")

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
