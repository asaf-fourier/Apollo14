"""Public Apollo14 tracing API."""

# Atlas configures XLA_FLAGS when it is imported. Load it before the public
# modules below import JAX so ordinary ``import apollo14`` gets that setup.
# Applications that import JAX first remain responsible for their own flags.
import atlas

from apollo14.combiner import build_default_system
from apollo14.projector import FovGrid, Projector, scan_directions
from apollo14.ray import Ray
from apollo14.route import (
    ABSORB,
    REFLECT,
    TRANSMIT,
    ElementRef,
    PathEntry,
    Route,
    absorb,
    branch_path,
    build_route,
    combiner_main_path,
    reflect,
    transmit,
)
from apollo14.trace import (
    TraceResult,
    prepare_route,
    trace,
    trace_rays,
)
