"""Stable public interface for portable Zemax position-space analysis.

Implementation is split by responsibility so detector-cube calculations, file
rendering, report navigation, and native OpticStudio archives can evolve
independently. This façade preserves the original imports used by generated
scripts and existing callers. All dependency modules are copied beside it in a
Zemax bundle.
"""

if __package__:  # Imported as part of Apollo14.
    from .eyebox_overlap_report import write_configured_eyebox_overlap_report
    from .html_plotting import format_compact_number
    from .position_space_common import (
        CSV_FLOAT_FORMAT,
        DETECTOR_FLUX_UNIT,
        NATIVE_DETECTOR_ARCHIVE_SCHEMA_VERSION,
        SCHEMA_VERSION,
        SOURCE_WAVENUMBER,
        SPECTRAL_MODE,
    )
    from .position_space_core import (
        DerivedDetectorSpec,
        PositionSpaceCube,
        SystemSpectrum,
        derive_detector_cube,
        derived_detector_entry,
        normalize_derived_detector_specs,
    )
    from .position_space_index import detector_directory_name, write_position_space_index
    from .position_space_native import NativeDetectorArchive
    from .position_space_rendering import _field_display, _format_angle_deg
    from .report_storage import read_csv_grid
else:  # Imported from the flat reporting directory in a generated bundle.
    from eyebox_overlap_report import write_configured_eyebox_overlap_report
    from html_plotting import format_compact_number
    from position_space_common import (  # type: ignore[no-redef]
        CSV_FLOAT_FORMAT,
        DETECTOR_FLUX_UNIT,
        NATIVE_DETECTOR_ARCHIVE_SCHEMA_VERSION,
        SCHEMA_VERSION,
        SOURCE_WAVENUMBER,
        SPECTRAL_MODE,
    )
    from position_space_core import (  # type: ignore[no-redef]
        DerivedDetectorSpec,
        PositionSpaceCube,
        SystemSpectrum,
        derive_detector_cube,
        derived_detector_entry,
        normalize_derived_detector_specs,
    )
    from position_space_index import detector_directory_name, write_position_space_index
    from position_space_native import NativeDetectorArchive
    from position_space_rendering import _field_display, _format_angle_deg
    from report_storage import read_csv_grid

__all__ = [
    "CSV_FLOAT_FORMAT",
    "DETECTOR_FLUX_UNIT",
    "NATIVE_DETECTOR_ARCHIVE_SCHEMA_VERSION",
    "SCHEMA_VERSION",
    "SOURCE_WAVENUMBER",
    "SPECTRAL_MODE",
    "DerivedDetectorSpec",
    "NativeDetectorArchive",
    "PositionSpaceCube",
    "SystemSpectrum",
    "_field_display",
    "_format_angle_deg",
    "derive_detector_cube",
    "derived_detector_entry",
    "detector_directory_name",
    "format_compact_number",
    "normalize_derived_detector_specs",
    "read_csv_grid",
    "write_configured_eyebox_overlap_report",
    "write_position_space_index",
]
