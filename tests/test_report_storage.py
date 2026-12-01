"""Storage contracts: byte preservation, legacy readers, and portable migration."""

import gzip
import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pytest

from apollo14.export.zemax.bundle import _write_generated_scripts
from apollo14.export.zemax.reporting.position_space_core import PositionSpaceCube, SystemSpectrum
from apollo14.export.zemax.reporting.position_space_native import NativeDetectorArchive
from apollo14.export.zemax.reporting.report_maintenance import compact_bundle, restore_native
from apollo14.export.zemax.reporting.report_storage import (
    compress_file,
    file_digest,
    read_csv_grid,
    restore_file,
)
from apollo14.eyebox_overlap import load_position_space


@pytest.fixture
def bundle(tmp_path):
    detector = {"index": 7, "comment": "pupil", "data": {
        "pixels_x": 3, "pixels_y": 2, "half_width_x": 3.0, "half_width_y": 1.0,
    }}
    sources = [{"index": index + 10, "label": f"field_{index}", "fov_angles_deg": [index, 0]}
               for index in range(2)]
    spectrum = SystemSpectrum([0.55])
    cube = PositionSpaceCube(detector, sources, spectrum)
    for index, source in enumerate(sources):
        cube.record(source["index"], [[0, index + 1 / 3, 2.5], [3.5, 0, 5.5]])
    cube.write(tmp_path / "out" / "pupil", slice_compression=None)
    archive = NativeDetectorArchive(tmp_path / "out", tmp_path, sources, [detector],
                                    spectrum, compression=None)
    for source in sources:
        path = archive.data_path(7, source["index"])
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(range(256)) * (source["index"] + 1))
        archive.record(7, source["index"], path)
    archive.write()
    return tmp_path


@pytest.mark.parametrize("compressed", [False, True])
def test_csv_reader_accepts_legacy_and_compressed_grids(tmp_path, compressed):
    path = tmp_path / "grid.csv"
    path.write_text("0,1e-12,3\r\n4,0,6\r\n", newline="")
    if compressed:
        compress_file(path, remove_original=True)
    assert read_csv_grid(path, shape=(2, 3)) == [[0, 1e-12, 3], [4, 0, 6]]
    assert read_csv_grid(path.with_suffix(".csv.gz")) == [[0, 1e-12, 3], [4, 0, 6]]


@pytest.mark.parametrize("content", ["", "1,2\n3\n", "nan,1\n", "inf,2\n"])
def test_csv_reader_rejects_invalid_grids(tmp_path, content):
    path = tmp_path / "grid.csv"
    path.write_text(content)
    with pytest.raises(ValueError):
        read_csv_grid(path)


def test_compression_and_restoration_are_lossless_and_refuse_conflicts(tmp_path):
    path = tmp_path / "field.DDR"
    original = bytes(range(256)) * 1000
    path.write_bytes(original)
    compressed = compress_file(path, remove_original=True)
    assert not path.exists()
    assert compressed.stat().st_size < len(original)
    assert restore_file(compressed).read_bytes() == original
    assert restore_file(compressed).read_bytes() == original  # Idempotent.
    path.write_bytes(b"different data")
    with pytest.raises(FileExistsError):
        compress_file(path, remove_original=True)
    with pytest.raises(FileExistsError):
        restore_file(compressed)
    assert path.read_bytes() == b"different data"
    assert gzip.decompress(compressed.read_bytes()) == original


def test_corrupt_archive_never_removes_source_or_publishes_restored_bytes(tmp_path):
    path = tmp_path / "grid.csv"
    path.write_bytes(b"1,2\n")
    compressed = tmp_path / "grid.csv.gz"
    compressed.write_bytes(b"not gzip")
    with pytest.raises(OSError):
        compress_file(path, remove_original=True)
    assert path.read_bytes() == b"1,2\n"
    path.unlink()
    with pytest.raises(OSError):
        restore_file(compressed)
    assert not path.exists()


def test_compaction_updates_links_and_metadata_without_changing_array_bytes(bundle):
    detector = bundle / "out" / "pupil"
    original_csv = {path.name: path.read_bytes() for path in (detector / "slices").glob("*.csv")}
    original_native = {path: path.read_bytes() for path in bundle.rglob("*.DDR")}
    npz_path = detector / "position_space.npz"
    with zipfile.ZipFile(npz_path) as archive:
        original_arrays = {name: archive.read(name) for name in archive.namelist() if name.endswith(".npy")}
    result = compact_bundle(bundle)
    assert result["csv_slices"] == 2
    assert result["native_snapshots"] == 2
    for name, data in original_csv.items():
        assert gzip.decompress((detector / "slices" / (name + ".gz")).read_bytes()) == data
        assert not (detector / "slices" / name).exists()
    metadata = json.loads((detector / "position_space.json").read_text())
    with zipfile.ZipFile(npz_path) as archive:
        assert json.loads(archive.read("metadata.json")) == metadata
        for name, data in original_arrays.items():
            assert archive.read(name) == data
    html = (detector / "position_space.html").read_text()
    for entry in metadata["files"]["slices"]:
        assert entry["csv"] in html
        assert (detector / entry["csv"]).is_file()
    restored = restore_native(bundle, field_number=1)
    assert len(restored) == 1
    assert restored[0].read_bytes() == original_native[restored[0]]
    for path in restore_native(bundle):
        assert path.read_bytes() == original_native[path]
    # An ordinary gunzip tool removes the archive; already restored data still works.
    restored_archive = restored[0].with_suffix(".DDR.gz")
    restored_archive.unlink()
    assert len(restore_native(bundle)) == 2
    # A second compaction removes restored duplicates, without doubling extensions.
    compact_bundle(bundle)
    assert not list(bundle.rglob("*.DDR"))
    assert not list(bundle.rglob("*.gz.gz"))
    assert len(restore_native(bundle)) == 2


@pytest.mark.parametrize("compact", [False, True])
def test_npz_first_loader_and_csv_only_fallback_preserve_field_order(bundle, compact):
    detector = bundle / "out" / "pupil"
    exact = load_position_space(detector).flux
    if compact:
        compact_bundle(bundle, native=False)
    np.testing.assert_array_equal(load_position_space(detector).flux, exact)
    (detector / "position_space.npz").unlink()
    metadata_path = detector / "position_space.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["files"]["slices"].reverse()
    metadata_path.write_text(json.dumps(metadata))
    loaded = load_position_space(detector)
    np.testing.assert_allclose(loaded.flux, exact, rtol=5e-10, atol=0)
    np.testing.assert_array_equal(loaded.pixel_x_center_mm, [-2, 0, 2])
    assert loaded.metadata_path == metadata_path


def test_native_restore_accepts_old_manifest_and_checks_new_checksums(bundle):
    path = bundle / "out" / "zemax_detector_data" / "native_detector_archive.json"
    manifest = json.loads(path.read_text())
    for entry in manifest["files"]:
        for key in ("stored_file", "compression", "sha256", "uncompressed_bytes"):
            entry.pop(key)
    manifest["schema_version"] = 3
    path.write_text(json.dumps(manifest))
    assert len(restore_native(bundle)) == 2
    compact_bundle(bundle)
    manifest = json.loads(path.read_text())
    manifest["files"][0]["sha256"] = "wrong"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="checksum mismatch"):
        restore_native(bundle)
    with pytest.raises(ValueError, match="checksum mismatch"):
        compact_bundle(bundle)
    assert not list(bundle.rglob("*.DDR"))


def test_manifest_paths_cannot_escape_selected_bundle(bundle):
    path = bundle / "out" / "zemax_detector_data" / "native_detector_archive.json"
    manifest = json.loads(path.read_text())
    manifest["files"][0]["file"] = "../outside.DDR"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="leaves the bundle"):
        compact_bundle(bundle)


def test_generated_storage_commands_run_without_site_packages_or_zemax(bundle):
    _write_generated_scripts(bundle)
    for options in (["--audit-storage"], ["--compact"], ["--restore-native", "--field", "1"]):
        completed = subprocess.run(
            [sys.executable, "-S", "build_and_run.py", *options], cwd=bundle,
            text=True, capture_output=True, check=True,
        )
        assert completed.stdout
    assert (bundle / "storage_audit.json").is_file()
    assert len(list(bundle.rglob("*.DDR"))) == 1
