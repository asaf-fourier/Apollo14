"""Audit, compact, and restore generated report bundles without Zemax or NumPy.

Migration changes storage only: CSV bytes and native snapshots are verified
before removal, and all NPY members retain their original bytes. JSON and HTML
links are published before redundant plain files are removed. Interrupted runs
can be repeated; differing pre-existing compressed files are never overwritten.
"""

import argparse
import json
import shutil
import zipfile
from collections import defaultdict
from pathlib import Path

if __package__:
    from .position_space_common import NATIVE_DETECTOR_ARCHIVE_SCHEMA_VERSION
    from .report_storage import (
        atomic_output,
        compress_file,
        compressed_path,
        file_digest,
        restore_file,
        stream_digest,
        write_json,
    )
else:
    from position_space_common import NATIVE_DETECTOR_ARCHIVE_SCHEMA_VERSION
    from report_storage import (
        atomic_output,
        compress_file,
        compressed_path,
        file_digest,
        restore_file,
        stream_digest,
        write_json,
    )


def inventory(directory):
    """Map every file by relative path, extension and parent; sizes are in bytes."""
    directory = Path(directory).resolve()
    files = []
    extensions = defaultdict(lambda: {"bytes": 0, "count": 0})
    directories = defaultdict(lambda: {"bytes": 0, "count": 0})
    for path in directory.rglob("*"):
        if not path.is_file():
            continue
        size = path.stat().st_size
        relative = path.relative_to(directory).as_posix()
        files.append({"path": relative, "bytes": size})
        extension = ("".join(path.suffixes[-2:]) if path.suffix == ".gz" else path.suffix).lower()
        for group in (extensions[extension], directories[path.parent.relative_to(directory).as_posix()]):
            group["bytes"] += size
            group["count"] += 1
    return {
        "total_bytes": sum(item["bytes"] for item in files),
        "file_count": len(files),
        "extensions": dict(extensions),
        "directories": dict(directories),
        "files": sorted(files, key=lambda item: (-item["bytes"], item["path"])),
    }


def _bundle_path(root, relative):
    """Keep manifest-driven reads and writes inside the selected bundle."""
    root = Path(root).resolve()
    path = (root / relative).resolve()
    try:
        path.relative_to(root)
    except ValueError as error:
        raise ValueError(f"Manifest path leaves the bundle: {relative}") from error
    return path


def _update_npz_metadata(path, metadata):
    """Replace embedded JSON, checking every other archive member byte for byte."""
    if not path.is_file():  # CSV-only exports are also supported.
        return
    with atomic_output(path) as temporary:
        expected = {}
        with zipfile.ZipFile(path) as source, zipfile.ZipFile(temporary, "w") as destination:
            for member in source.infolist():
                if member.filename == "metadata.json":
                    continue
                with source.open(member) as reader:
                    expected[member.filename] = stream_digest(reader)
                with source.open(member) as reader, destination.open(member, "w") as writer:
                    shutil.copyfileobj(reader, writer)
            destination.writestr("metadata.json", json.dumps(metadata, allow_nan=False),
                                 compress_type=zipfile.ZIP_DEFLATED)
        with zipfile.ZipFile(temporary) as result:
            for name, digest in expected.items():
                with result.open(name) as reader:
                    if stream_digest(reader) != digest:
                        raise OSError(f"NPZ member changed during migration: {path}: {name}")


def _gzip_copy(path):
    """Accept both a new migration and an interrupted run with only gzip present."""
    compressed = compressed_path(path, "gzip")
    if path.is_file():
        compress_file(path)
    elif not compressed.is_file():
        raise FileNotFoundError(path)
    size, checksum = file_digest(compressed, decompress=True)
    return compressed, size, checksum


def _compact_detector(metadata_path):
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("schema") != "apollo14.position_space":
        raise ValueError(f"Unsupported position-space metadata: {metadata_path}")
    directory = metadata_path.parent
    replacements = {}
    originals = []
    for entry in metadata["files"]["slices"]:
        stored = _bundle_path(directory, entry["csv"])
        original = stored.with_suffix("") if stored.suffix == ".gz" else stored
        if original.suffix != ".csv":
            raise ValueError(f"Expected a CSV slice: {original}")
        compressed, _size, _checksum = _gzip_copy(original)
        relative = compressed.relative_to(directory).as_posix()
        replacements[original.relative_to(directory).as_posix()] = relative
        entry["csv"] = relative
        entry["csv_compression"] = "gzip"
        originals.append(original)
    metadata["files"]["numeric_primary"] = "npz"
    _update_npz_metadata(directory / "position_space.npz", metadata)
    write_json(metadata_path, metadata)
    html_path = _bundle_path(directory, metadata["files"].get("html", "position_space.html"))
    if html_path.is_file():
        page = html_path.read_text(encoding="utf-8")
        # Match a complete JSON string or HTML attribute to avoid doubling .gz
        # during an idempotent migration. Generated slice names contain no quotes.
        for before, after in replacements.items():
            page = page.replace('"' + before + '"', '"' + after + '"')
        page = page.replace('<a id="csv" href="">open raw pixel grid</a>',
                            '<a id="csv" href="" download>download pixel grid</a>')
        with atomic_output(html_path) as temporary:
            temporary.write_text(page, encoding="utf-8")
    for original in originals:
        if original.is_file():
            compress_file(original, remove_original=True)
    return len(originals)


def _compact_native(root):
    manifest_path = root / "out" / "zemax_detector_data" / "native_detector_archive.json"
    if not manifest_path.is_file():
        return 0
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema") != "apollo14.native_detector_archive":
        raise ValueError(f"Unsupported native archive manifest: {manifest_path}")
    originals = []
    for entry in manifest["files"]:
        original = _bundle_path(root, entry["file"])
        if original.suffix.lower() != ".ddr":
            raise ValueError(f"Expected a native .DDR snapshot: {original}")
        compressed, size, checksum = _gzip_copy(original)
        _check_native_digest(entry, compressed, size, checksum)
        entry.update({
            "stored_file": compressed.relative_to(root).as_posix(),
            "compression": "gzip",
            "uncompressed_bytes": size,
            "sha256": checksum,
        })
        originals.append(original)
    manifest["schema_version"] = NATIVE_DETECTOR_ARCHIVE_SCHEMA_VERSION
    manifest["format"]["compression"] = "gzip"
    instruction = "Before the ZPL viewer, run: python build_and_run.py --restore-native"
    prerequisites = manifest["viewer"].setdefault("manual_prerequisites", [])
    if instruction not in prerequisites:
        prerequisites.append(instruction)
    macro = _bundle_path(root, manifest["viewer"]["macro"])
    if macro.is_file():
        text = macro.read_text(encoding="utf-8")
        if instruction not in text:
            with atomic_output(macro) as temporary:
                temporary.write_text(f'PRINT "{instruction}"\n' + text, encoding="utf-8")
    write_json(manifest_path, manifest)
    for original in originals:
        if original.is_file():
            compress_file(original, remove_original=True)
    return len(originals)


def _check_native_digest(entry, path, size, checksum):
    """Respect recorded provenance when re-compacting an already migrated bundle."""
    if "sha256" in entry and checksum != entry["sha256"]:
        raise ValueError(f"Native snapshot checksum mismatch: {path}")
    if "uncompressed_bytes" in entry and size != entry["uncompressed_bytes"]:
        raise ValueError(f"Native snapshot size mismatch: {path}")


def compact_bundle(directory, *, native=True, progress=None):
    """Compact a bundle's large slices and optionally its exact native snapshots."""
    root = Path(directory).resolve()
    if not (root / "out").is_dir():
        raise ValueError(f"Expected a generated bundle with an out directory: {root}")
    before = inventory(root)
    csv_count = 0
    for metadata in sorted((root / "out").glob("*/position_space.json")):
        if progress:
            progress(f"Compacting CSV slices: {metadata.parent.name}")
        csv_count += _compact_detector(metadata)
    if progress and native:
        progress("Compacting native detector snapshots (lossless verification enabled)")
    native_count = _compact_native(root) if native else 0
    return {
        "schema": "apollo14.report_storage_audit", "schema_version": 1,
        "before": before, "after": inventory(root),
        "csv_slices": csv_count, "native_snapshots": native_count,
    }


def restore_native(directory, *, field_number=None):
    """Restore all fields, or a one-based field, accepting old raw-only manifests."""
    root = Path(directory).resolve()
    path = root / "out" / "zemax_detector_data" / "native_detector_archive.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    records = [entry for entry in manifest["files"]
               if field_number is None or entry["field_number"] == field_number]
    if not records:
        raise ValueError(f"No native detector snapshots for field {field_number}.")
    restored = []
    for entry in records:
        original = _bundle_path(root, entry["file"])
        stored = _bundle_path(root, entry.get("stored_file", entry["file"]))
        if not stored.is_file() and compressed_path(original, "gzip").is_file():
            stored = compressed_path(original, "gzip")
        elif not stored.is_file() and original.is_file():
            stored = original  # Also accept files restored with an ordinary gunzip tool.
        compressed = stored.suffix == ".gz"
        size, checksum = file_digest(stored, decompress=compressed)
        _check_native_digest(entry, stored, size, checksum)
        if compressed:
            if stored.with_suffix("") != original:
                raise ValueError(f"Native archive has a conflicting restore path: {stored}")
            restored.append(restore_file(stored))
        else:
            restored.append(original)
    return restored


def format_inventory(data):
    lines = [f"Total: {data['total_bytes'] / 1024**2:.2f} MiB in {data['file_count']} files",
             "", "By file type:"]
    for extension, group in sorted(data["extensions"].items(), key=lambda item: -item[1]["bytes"]):
        lines.append(f"{group['bytes'] / 1024**2:10.2f} MiB  {group['count']:5}  {extension}")
    lines.extend(["", "Largest files:"])
    lines.extend(f"{item['bytes'] / 1024**2:10.2f} MiB  {item['path']}" for item in data["files"][:20])
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("audit", "compact", "restore-native"))
    parser.add_argument("bundle", type=Path)
    parser.add_argument("--keep-native", action="store_true", help="Compact only CSV slices.")
    parser.add_argument("--field", type=int, help="Restore one one-based field number.")
    args = parser.parse_args(argv)
    if args.action == "restore-native":
        restored = restore_native(args.bundle, field_number=args.field)
        print(f"Restored {len(restored)} native snapshots; compressed copies retained.")
    elif args.action == "compact":
        result = compact_bundle(args.bundle, native=not args.keep_native, progress=print)
        write_json(args.bundle / "storage_audit.json", result)
        text = ("BEFORE\n" + format_inventory(result["before"]) + "\n\nAFTER\n"
                + format_inventory(result["after"]) + "\n\n"
                "CSV slices: gzip-compressed text; NPZ retains full float64 arrays.\n"
                "Restore native viewer files: python build_and_run.py --restore-native\n"
                "Restore one field: python build_and_run.py --restore-native --field 1\n")
        (args.bundle / "STORAGE.txt").write_text(text, encoding="utf-8")
        print(text)
    else:
        print(format_inventory(inventory(args.bundle)))


if __name__ == "__main__":
    main()
