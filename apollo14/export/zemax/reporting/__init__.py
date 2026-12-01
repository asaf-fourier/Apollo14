"""Portable report generation copied into each Zemax export bundle.

The package is organized by responsibility:

* ``html_plotting`` owns numeric scales and row averages; matrices use [y][x].
* ``report_interactions`` owns script-safe JSON, Zero controls, axis captions,
  and the shared mean-over-X profile controller. Writers pass coordinates and
  units from their numeric data rather than estimating them from bitmap colors.
* ``report_storage`` owns compression defaults and plain/gzip CSV I/O.
* ``report_maintenance`` audits sizes, migrates stored reports, and restores native
  detector files. Migrations retain NPY bytes and update both copies of metadata.
* ``position_space_*`` owns detector-cube storage, plots, and the report index.
* ``eyebox_overlap_geometry`` owns dependency-free convex geometry.
* ``eyebox_overlap_core`` turns per-field flux into dense polygons and overlap.
* ``eyebox_overlap_report`` adapts completed cubes and writes report artifacts.
* ``eyebox_overlap_report_template`` contains the offline HTML presentation.
* ``zemax_eyebox_hit_angles`` builds the relative-intensity threshold report
  from a completed eyebox cube; ``eyebox_hit_angles_template`` presents it.
* ``zemax_model_report`` reads the exported prescription and Polygon Object
  files; ``zemax_model_report_template`` presents their 2D, 3D, and numeric
  model description. ``mirror_geometry`` derives the dimensioned parallel
  mirror stack and ``mirror_geometry_template`` renders its inline SVG tab.
* ``zemax_*`` modules generate the remaining Zemax-side analyses.

Modules listed by :data:`apollo14.export.zemax.bundle.PORTABLE_REPORT_MODULES`
must remain standard-library-only and compatible with the Zemax Python 3.8
runtime.

They support both package imports in Apollo14 and flat imports after copying
into ``scripts/reporting``. Add any new helper module to that bundle manifest.
Browser assets stay inline so generated HTML also works directly from disk.
"""
