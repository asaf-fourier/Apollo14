"""Compatibility alias for :mod:`apollo14.export.zemax.reporting.position_space_rendering`.

The implementation is Zemax-specific and lives in the canonical package above.
Keeping this earlier import path as a thin alias avoids maintaining two copies
while allowing existing callers to migrate without an abrupt import failure.
"""

from apollo14.export.zemax.reporting import position_space_rendering as _implementation

__all__ = getattr(
    _implementation,
    "__all__",
    tuple(name for name in dir(_implementation) if not name.startswith("_")),
)


def __getattr__(name):
    """Delegate attribute access to the canonical implementation."""
    return getattr(_implementation, name)


def __dir__():
    """Expose canonical names to interactive help and introspection."""
    return sorted(set(globals()) | set(dir(_implementation)))
