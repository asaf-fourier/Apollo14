"""Render coating-material dispersion directly from an exported Zemax file.

This portable report helper uses only the standard library. Tables, SVG
curves, CSV downloads, and wavelength inspection all use the same MATE rows.
"""

import csv
import html
import math
import re
from pathlib import Path

if __package__:
    from .html_plotting import format_compact_number, nice_scale
    from .report_interactions import json_for_script
else:
    from html_plotting import format_compact_number, nice_scale
    from report_interactions import json_for_script


_SAFE_NAME = re.compile(r"^[A-Za-z0-9_.-]+$")
_SECTION_KEYWORDS = {"MATE", "COAT", "IDEAL", "TABLE", "TAPR"}
_PLOT_WIDTH = 560
_PLOT_HEIGHT = 310
_PLOT_LEFT = 72
_PLOT_TOP = 22
_PLOT_INNER_WIDTH = 466
_PLOT_INNER_HEIGHT = 224


def read_coating_materials(coating_path, mirrors):
    """Return distinct referenced materials and per-stack layer anchor links."""
    tables, stacks = _read_coating_file(coating_path)
    used_materials = {}
    referenced_stacks = {}
    for mirror in mirrors:
        stack_name = mirror["stack_coating_name"]
        if stack_name is None:
            continue
        if stack_name not in stacks:
            raise ValueError(f"Physical stack {stack_name!r} is missing from the coating file.")
        stack = stacks[stack_name]
        if len(stack) != len(mirror["layers"]):
            raise ValueError(
                f"Stack {stack_name!r} has {len(stack)} layers in the coating file "
                f"and {len(mirror['layers'])} in the saved recipe."
            )
        referenced_stacks[stack_name] = stack
        # Counts are checked above; the Zemax Python 3.8 host has no strict zip.
        for material_name, layer in zip(stack, mirror["layers"]):  # noqa: B905
            samples = tables.get(material_name)
            if not samples:
                raise ValueError(
                    f"No MATE samples were exported for material {material_name!r} "
                    f"used by {stack_name!r}."
                )
            material = used_materials.setdefault(
                material_name,
                {"zemax_name": material_name, "names": set(), "samples": samples},
            )
            material["names"].add(layer["material"])

    materials = []
    anchors = {}
    for index, material_name in enumerate(sorted(used_materials)):
        material = used_materials[material_name]
        anchor = f"coating-material-{index + 1}"
        anchors[material_name] = anchor
        materials.append({
            "name": " / ".join(sorted(material["names"])),
            "zemax_name": material_name,
            "anchor": anchor,
            "csv_name": f"{material_name}.csv",
            "samples": material["samples"],
        })
    layer_links = {
        stack_name: [anchors[name] for name in stack]
        for stack_name, stack in referenced_stacks.items()
    }
    return materials, layer_links


def _read_coating_file(path):
    """Read MATE samples and COAT material references, ignoring other coatings."""
    tables = {}
    stacks = {}
    section = None
    current_name = None
    for line_number, line in enumerate(
        Path(path).read_text(encoding="utf-8-sig").splitlines(), start=1
    ):
        fields = line.partition("!")[0].split()
        if not fields:
            continue
        keyword = fields[0].upper()
        if keyword in _SECTION_KEYWORDS:
            section = keyword
            current_name = None
            if keyword in {"MATE", "COAT"}:
                if len(fields) != 2 or not _SAFE_NAME.fullmatch(fields[1]) or fields[1] in {".", ".."}:
                    raise ValueError(f"Invalid {keyword} name on coating-file line {line_number}.")
                current_name = fields[1]
                destination = tables if keyword == "MATE" else stacks
                if current_name in destination:
                    raise ValueError(f"Duplicate {keyword} definition {current_name!r}.")
                destination[current_name] = []
            continue
        if section == "MATE":
            if len(fields) != 3:
                raise ValueError(
                    f"MATE {current_name!r}, line {line_number}: expected wavelength, n, k."
                )
            try:
                wavelength_um, real, imaginary = map(float, fields)
            except ValueError as error:
                raise ValueError(
                    f"MATE {current_name!r}, line {line_number}: invalid numeric samples."
                ) from error
            wavelength_nm = wavelength_um * 1000.0
            if (
                not all(math.isfinite(value) for value in (wavelength_nm, real, imaginary))
                or wavelength_nm <= 0
                or (tables[current_name] and wavelength_nm <= tables[current_name][-1][0])
            ):
                raise ValueError(
                    f"MATE {current_name!r}: samples must be finite, with positive, "
                    "strictly increasing wavelengths."
                )
            tables[current_name].append([wavelength_nm, real, imaginary])
        elif section == "COAT":
            if len(fields) < 3:
                raise ValueError(
                    f"COAT {current_name!r}, line {line_number}: incomplete physical layer."
                )
            stacks[current_name].append(fields[0])
    return tables, stacks


def write_material_csvs(materials, directory):
    """Write the exact exported optical samples with wavelengths in nm."""
    for material in materials:
        path = Path(directory) / material["csv_name"]
        with path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(["wavelength_nm", "n", "k"])
            writer.writerows(
                [format(value, ".12g") for value in row]
                for row in material["samples"]
            )


def render_materials_section(materials, problem=None):
    """Render one pair of plots and one full sample table per Zemax material."""
    if problem:
        body = f'<p class="empty">Material data unavailable: {html.escape(problem)}</p>'
    elif not materials:
        body = '<p class="empty">No physical coating materials were included in this report.</p>'
    else:
        body = "".join(_render_material(material) for material in materials)
    return f"""
<section class="coating-materials" id="coating-materials">
  <h2>Coating material refractive indices</h2>
  <p>These plots and tables read the <code>MATE</code> samples in the exported coating
  file. Wavelength is in nm; <strong>n</strong> is the refractive index and
  <strong>k</strong> is the extinction coefficient. OpticStudio interpolates both
  values linearly between samples.</p>
  <p>OpticStudio allows at most 120 samples per coating material. Larger source
  tables are reduced during export with checked interpolation errors; the coating
  file records the source and exported sample counts and the measured errors.
  The tables below contain every exported sample.</p>
  {body}
</section>
"""


def _render_material(material):
    name = html.escape(material["name"])
    samples = material["samples"]
    anchor = material["anchor"]
    minimum_nm, maximum_nm = samples[0][0], samples[-1][0]
    initial_nm = (minimum_nm + maximum_nm) / 2
    zero_absorption = (
        " The exported k is zero at every sample."
        if all(row[2] == 0.0 for row in samples) else ""
    )
    rows = "".join(
        "<tr>" + "".join(f'<td class="number">{value:.12g}</td>' for value in row) + "</tr>"
        for row in samples
    )
    return f"""
<article class="material-card" id="{anchor}">
  <h3>{name}</h3>
  <p class="material-source">Zemax material <code>{html.escape(material["zemax_name"])}</code>
  · {len(samples):,} samples · {minimum_nm:.9g}–{maximum_nm:.9g} nm.{zero_absorption}</p>
  <div class="material-plots">
    {_render_plot(material, value_index=1, label="Refractive index n", color="#3366cc")}
    {_render_plot(material, value_index=2, label="Extinction coefficient k", color="#a45116")}
  </div>
  <div class="material-inspector">
    <label for="{anchor}-wavelength">Inspect wavelength (nm)
      <input id="{anchor}-wavelength" type="number" step="any"
        min="{minimum_nm:.12g}" max="{maximum_nm:.12g}" value="{initial_nm:.12g}"
        data-material-input="{anchor}">
    </label>
    <output id="{anchor}-readout" class="material-readout" aria-live="polite">
      Move over a plot or enter a wavelength to inspect n and k.
    </output>
  </div>
  <details class="material-table" open>
    <summary>RI table — all {len(samples):,} exported samples</summary>
    <p><a href="{html.escape(material["csv_name"], quote=True)}" download>Download wavelength, n, k as CSV</a></p>
    <div class="material-table-scroll" tabindex="0" aria-label="{name} refractive-index samples">
      <table>
        <caption>Exact exported samples for {name}; wavelength converted from µm to nm.</caption>
        <thead><tr><th>Wavelength (nm)</th><th>Refractive index n</th><th>Extinction coefficient k</th></tr></thead>
        <tbody>{rows}</tbody>
      </table>
    </div>
  </details>
</article>
"""


def _render_plot(material, *, value_index, label, color):
    samples = material["samples"]
    horizontal = nice_scale(samples[0][0], samples[-1][0], target_intervals=5)
    values = [row[value_index] for row in samples]
    vertical = nice_scale(min(values), max(values), target_intervals=4)
    # A zero k curve needs only one labelled tick, centred in the panel.
    vertical_minimum = vertical["minimum"]
    vertical_maximum = vertical["maximum"]
    if vertical_minimum == vertical_maximum:
        vertical_minimum -= 0.5
        vertical_maximum += 0.5

    def screen_x(value):
        return _PLOT_LEFT + (
            (value - horizontal["minimum"])
            / (horizontal["maximum"] - horizontal["minimum"]) * _PLOT_INNER_WIDTH
        )

    def screen_y(value):
        return _PLOT_TOP + (
            (vertical_maximum - value)
            / (vertical_maximum - vertical_minimum) * _PLOT_INNER_HEIGHT
        )

    grid = []
    bottom = _PLOT_TOP + _PLOT_INNER_HEIGHT
    right = _PLOT_LEFT + _PLOT_INNER_WIDTH
    for tick in horizontal["ticks"]:
        coordinate = screen_x(tick)
        grid.append(
            f'<line class="plot-grid" x1="{coordinate:.3f}" y1="{_PLOT_TOP}" '
            f'x2="{coordinate:.3f}" y2="{bottom}"/>'
            f'<text x="{coordinate:.3f}" y="{bottom + 22}" text-anchor="middle">'
            f'{format_compact_number(tick, 5)}</text>'
        )
    for tick in vertical["ticks"]:
        coordinate = screen_y(tick)
        grid.append(
            f'<line class="plot-grid" x1="{_PLOT_LEFT}" y1="{coordinate:.3f}" '
            f'x2="{right}" y2="{coordinate:.3f}"/>'
            f'<text x="{_PLOT_LEFT - 10}" y="{coordinate + 4:.3f}" text-anchor="end">'
            f'{format_compact_number(tick, 5)}</text>'
        )
    if len(samples) == 1:
        curve_samples = [
            (horizontal["minimum"], samples[0][value_index]),
            (horizontal["maximum"], samples[0][value_index]),
        ]
    else:
        curve_samples = [(row[0], row[value_index]) for row in samples]
    coordinates = " ".join(
        f"{screen_x(wavelength):.3f},{screen_y(value):.3f}"
        for wavelength, value in curve_samples
    )
    title = html.escape(f"{material['name']} — {label} versus wavelength")
    return f"""
<figure class="material-plot">
  <figcaption>{label}</figcaption>
  <svg viewBox="0 0 {_PLOT_WIDTH} {_PLOT_HEIGHT}" role="img" aria-label="{title}"
    data-material-plot="{material["anchor"]}" data-value-index="{value_index}"
    data-x-min="{horizontal["minimum"]:.12g}" data-x-max="{horizontal["maximum"]:.12g}"
    data-y-min="{vertical_minimum:.12g}" data-y-max="{vertical_maximum:.12g}">
    <title>{title}</title>
    <desc>All {len(samples)} exported samples. Read exact values in the RI table below.</desc>
    <rect width="{_PLOT_WIDTH}" height="{_PLOT_HEIGHT}" fill="white"/>
    {"".join(grid)}
    <path class="plot-axis" d="M{_PLOT_LEFT},{_PLOT_TOP}V{bottom}H{right}"/>
    <text x="{_PLOT_LEFT + _PLOT_INNER_WIDTH / 2}" y="{_PLOT_HEIGHT - 14}"
      text-anchor="middle">Wavelength (nm)</text>
    <text transform="translate(18,{_PLOT_TOP + _PLOT_INNER_HEIGHT / 2}) rotate(-90)"
      text-anchor="middle">{"n" if value_index == 1 else "k"}</text>
    <polyline class="material-curve" points="{coordinates}" fill="none" stroke="{color}"/>
    <line class="material-cursor" y1="{_PLOT_TOP}" y2="{bottom}" visibility="hidden"/>
    <circle class="material-point" r="4" fill="{color}" visibility="hidden"/>
  </svg>
</figure>
"""


def material_plot_assets(materials):
    if not materials:
        return ""
    payload = {
        "materials": materials,
        "plot": {
            "left": _PLOT_LEFT, "top": _PLOT_TOP,
            "width": _PLOT_INNER_WIDTH, "height": _PLOT_INNER_HEIGHT,
        },
    }
    return (
        '<script id="coating-material-data" type="application/json">'
        + json_for_script(payload)
        + "</script>\n<script>"
        + MATERIAL_PLOT_SCRIPT
        + "</script>"
    )


MATERIAL_STYLES = """
.coating-materials { display:grid; gap:18px; margin-bottom:32px; }
.coating-materials > p { margin:0; }
.material-card { border:1px solid var(--border); border-radius:4px; padding:18px; min-width:0; }
.material-card h3 { margin:0; font-size:1.2rem; }
.material-source { font-size:.9rem; margin:.65rem 0 1rem; overflow-wrap:anywhere; }
.material-plots { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:16px; }
.material-plot { margin:0; min-width:0; }
.material-plot figcaption { font-weight:600; margin-bottom:8px; }
.material-plot svg { display:block; width:100%; height:auto; cursor:crosshair; }
.material-plot text { fill:#54595d; font:13px "Segoe UI",system-ui,sans-serif; }
.plot-grid { stroke:#eaecf0; stroke-width:1; }
.plot-axis { stroke:#a2a9b1; stroke-width:1; fill:none; }
.material-curve { stroke-width:2.2; stroke-linejoin:round; }
.material-cursor { stroke:#72777d; stroke-width:1; stroke-dasharray:4 3; }
.material-inspector { display:flex; flex-wrap:wrap; gap:12px 22px; align-items:end; margin:12px 0 18px; }
.material-inspector label { display:grid; gap:5px; color:var(--muted); font-size:.85rem; }
.material-inspector input { width:180px; padding:7px 9px; border:1px solid #a2a9b1; border-radius:3px; font:inherit; }
.material-readout { padding-bottom:7px; font-variant-numeric:tabular-nums; font-size:.9rem; }
.material-table summary { cursor:pointer; font-weight:600; padding:8px 0; }
.material-table p { margin:4px 0 12px; font-size:.88rem; }
.material-table-scroll { max-height:280px; overflow:auto; border-bottom:1px solid var(--border); }
.material-table th { position:sticky; top:0; z-index:1; }
.material-table td { padding:6px 10px; }
.mirrors-heading { margin:0 0 18px; }
@media(max-width:800px) { .material-plots { grid-template-columns:1fr; } }
@media(max-width:600px) { .material-card { padding:13px; } }
"""


MATERIAL_PLOT_SCRIPT = r"""
const CoatingMaterialPlots = (() => {
  function interpolate(samples, wavelength) {
    if (wavelength <= samples[0][0]) return samples[0].slice();
    const last = samples.length - 1;
    if (wavelength >= samples[last][0]) return samples[last].slice();
    let lower = 0, upper = last;
    while (upper - lower > 1) {
      const middle = Math.floor((lower + upper) / 2);
      if (samples[middle][0] <= wavelength) lower = middle;
      else upper = middle;
    }
    const fraction = (wavelength - samples[lower][0]) / (samples[upper][0] - samples[lower][0]);
    return [wavelength,
      samples[lower][1] + fraction * (samples[upper][1] - samples[lower][1]),
      samples[lower][2] + fraction * (samples[upper][2] - samples[lower][2])];
  }
  function attach(payload) {
    const geometry = payload.plot;
    for (const material of payload.materials) {
      const card = document.getElementById(material.anchor);
      const input = card.querySelector('[data-material-input]');
      const readout = card.querySelector('.material-readout');
      const plots = card.querySelectorAll('[data-material-plot]');
      const format = value => Number(value.toPrecision(10)).toString();
      function inspect(wavelength, updateInput) {
        if (!Number.isFinite(wavelength)) return;
        const sample = interpolate(material.samples, wavelength);
        if (updateInput) input.value = format(sample[0]);
        readout.textContent = `${format(sample[0])} nm · n = ${format(sample[1])} · k = ${format(sample[2])}`;
        for (const plot of plots) {
          const xMin = Number(plot.dataset.xMin), xMax = Number(plot.dataset.xMax);
          const yMin = Number(plot.dataset.yMin), yMax = Number(plot.dataset.yMax);
          const x = geometry.left + (sample[0] - xMin) / (xMax - xMin) * geometry.width;
          const y = geometry.top + (yMax - sample[Number(plot.dataset.valueIndex)]) /
            (yMax - yMin) * geometry.height;
          const cursor = plot.querySelector('.material-cursor');
          cursor.setAttribute('x1', x); cursor.setAttribute('x2', x);
          cursor.setAttribute('visibility', 'visible');
          const point = plot.querySelector('.material-point');
          point.setAttribute('cx', x); point.setAttribute('cy', y);
          point.setAttribute('visibility', 'visible');
        }
      }
      for (const plot of plots) {
        plot.addEventListener('pointermove', event => {
          const transform = plot.getScreenCTM();
          if (!transform) return;
          const point = plot.createSVGPoint();
          point.x = event.clientX; point.y = event.clientY;
          const local = point.matrixTransform(transform.inverse());
          if (local.x < geometry.left || local.x > geometry.left + geometry.width ||
              local.y < geometry.top || local.y > geometry.top + geometry.height) return;
          const minimum = Number(plot.dataset.xMin), maximum = Number(plot.dataset.xMax);
          inspect(minimum + (local.x - geometry.left) / geometry.width * (maximum - minimum), true);
        });
      }
      input.addEventListener('input', () => inspect(input.valueAsNumber, false));
      input.addEventListener('change', () => inspect(input.valueAsNumber, true));
      inspect(input.valueAsNumber, false);
    }
  }
  return {interpolate, attach};
})();
if (typeof document !== 'undefined') {
  const payload = document.getElementById('coating-material-data');
  if (payload) CoatingMaterialPlots.attach(JSON.parse(payload.textContent));
}
"""
