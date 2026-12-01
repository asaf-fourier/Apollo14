"""Lossless storage primitives shared by report writers and maintenance tools.

NPZ remains the authoritative float64 detector cube. Large CSV downloads and
native detector snapshots use gzip; small summaries remain ordinary text.
Only the standard library is used, including on the Zemax Python 3.8 host.
"""

import csv
import gzip
import hashlib
import json
import math
import os
import tempfile
from contextlib import contextmanager
from pathlib import Path

DEFAULT_SLICE_COMPRESSION = "gzip"
DEFAULT_NATIVE_COMPRESSION = "gzip"
GZIP_LEVEL = 6
COPY_CHUNK_BYTES = 1024 * 1024


def compressed_path(path, compression):
    """Resolve a storage policy without changing the logical file format."""
    if compression not in (None, "gzip"):
        raise ValueError("Compression must be None or 'gzip'.")
    path = Path(path)
    return path if compression is None else path.with_name(path.name + ".gz")


def open_report_text(path, mode="rt"):
    """Open either legacy plain text or gzip text with identical CSV semantics."""
    path = Path(path)
    if "b" in mode:
        raise ValueError("open_report_text requires text mode.")
    if path.suffix == ".gz":
        return gzip.open(path, mode, encoding="utf-8", newline="", compresslevel=GZIP_LEVEL)
    return path.open(mode, encoding="utf-8", newline="")


def read_csv_grid(path, *, shape=None):
    """Read a rectangular numeric grid from .csv or .csv.gz, preserving row order.

    A missing legacy .csv name also resolves to its compressed sibling. ``shape``
    is optional (pixel_y, pixel_x), useful when validating against a manifest.
    """
    path = Path(path)
    if not path.is_file() and path.suffix == ".csv":
        path = compressed_path(path, "gzip")
    elif not path.is_file() and path.suffix == ".gz" and path.with_suffix("").is_file():
        path = path.with_suffix("")
    with open_report_text(path) as handle:
        rows = [[float(value) for value in row] for row in csv.reader(handle)]
    width = len(rows[0]) if rows else 0
    if not width or any(len(row) != width for row in rows):
        raise ValueError(f"CSV grid must be a non-empty rectangle: {path}")
    if any(not math.isfinite(value) for row in rows for value in row):
        raise ValueError(f"CSV grid contains a non-finite value: {path}")
    if shape is not None and (len(rows), width) != tuple(shape):
        raise ValueError(f"CSV grid shape {(len(rows), width)} does not match {tuple(shape)}: {path}")
    return rows


@contextmanager
def atomic_output(path):
    """Yield a sibling temporary path, publishing it only after successful writes."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    os.close(descriptor)
    temporary = Path(name)
    try:
        yield temporary
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_json(path, payload):
    with atomic_output(path) as temporary:
        temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def stream_digest(handle):
    """Return byte count and SHA-256 without loading a whole snapshot into memory."""
    digest = hashlib.sha256()
    size = 0
    for block in iter(lambda: handle.read(COPY_CHUNK_BYTES), b""):
        digest.update(block)
        size += len(block)
    return size, digest.hexdigest()


def file_digest(path, *, decompress=False):
    opener = gzip.open if decompress else open
    with opener(path, "rb") as handle:
        return stream_digest(handle)


def compress_file(path, *, remove_original=False, overwrite=False):
    """Publish verified gzip bytes before optionally removing their original.

    Existing archives must match, unless a writer explicitly replaces a previous
    run's snapshot. A failed write or checksum comparison leaves the source intact.
    """
    path = Path(path)
    destination = compressed_path(path, "gzip")
    original_digest = file_digest(path)
    if destination.exists() and not overwrite:
        if file_digest(destination, decompress=True) != original_digest:
            raise FileExistsError(f"Compressed file differs from its source: {destination}")
    else:
        with atomic_output(destination) as temporary:
            with path.open("rb") as source, temporary.open("wb") as output:  # noqa: SIM117 - Python 3.8; gzip needs output.
                with gzip.GzipFile(filename="", mode="wb", fileobj=output,
                                   compresslevel=GZIP_LEVEL, mtime=0) as compressed:
                    for block in iter(lambda: source.read(COPY_CHUNK_BYTES), b""):
                        compressed.write(block)
            if file_digest(temporary, decompress=True) != original_digest:
                raise OSError(f"Gzip verification failed: {path}")
    if remove_original:
        # Also detect a source modified while it was being compressed.
        if file_digest(path) != original_digest:
            raise OSError(f"Source changed while being compressed: {path}")
        path.unlink()
    return destination


def restore_file(path):
    """Restore exact bytes alongside a gzip archive, refusing conflicting files."""
    path = Path(path)
    if path.suffix != ".gz":
        raise ValueError(f"Expected a .gz archive: {path}")
    destination = path.with_suffix("")
    expected = file_digest(path, decompress=True)
    if destination.exists():
        if file_digest(destination) != expected:
            raise FileExistsError(f"Refusing to replace a different restored file: {destination}")
        return destination
    with atomic_output(destination) as temporary:
        with gzip.open(path, "rb") as source, temporary.open("wb") as output:
            for block in iter(lambda: source.read(COPY_CHUNK_BYTES), b""):
                output.write(block)
        if file_digest(temporary) != expected:
            raise OSError(f"Restored file verification failed: {path}")
    return destination
