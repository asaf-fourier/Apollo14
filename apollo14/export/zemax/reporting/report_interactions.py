"""Shared payload serialization and browser controls for portable Zemax reports.

All heatmaps use the same nearest-zero selection, coordinate captions, and
row-average graph. Assets are inlined so reports also work via ``file://``
on the OpticStudio computer, with no web server or third-party libraries.
"""

import json


def json_for_script(data):
    """Encode finite JSON for either a script assignment or an application/json tag.

    Escape '<' so labels containing HTML cannot close or change the parser state
    of the enclosing script. Undefined numeric samples must be supplied as None.
    """
    return json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", "\\u003c")


def with_report_interactions(page):
    """Include the shared browser assets before a report's own scripts run."""
    return page.replace("</head>", _STYLE + "<script>" + SCRIPT + "</script>\n</head>", 1)


_STYLE = """<style>
.report-zero-control { display:flex; gap:8px; align-items:end; min-width:0; }
.report-zero-control label { min-width:0; flex:1; }
.report-zero-control select { min-width:0; max-width:100%; width:100%; }
.report-zero-button { flex:none; padding:8px 12px; border:1px solid #537699;
  border-radius:6px; background:#21374d; color:#edf3fb; cursor:pointer; font:inherit; }
.report-zero-button:disabled { opacity:.5; cursor:default; }
.report-axes-legend { margin:10px 0; font-size:.84rem; line-height:1.5; }
.report-profile { margin:18px 0 0; padding-top:12px; border-top:1px solid #53677d; }
.report-profile figcaption { font-weight:600; margin-bottom:8px; }
.report-profile canvas { display:block; width:100%; max-width:900px; height:auto;
  margin:0 auto; background:#0a1120; border-radius:6px; }
.report-profile p { margin:8px 0 0; font-size:.8rem; line-height:1.45; color:inherit; }
.report-profile-readout { min-height:1.5em; font-variant-numeric:tabular-nums; }
</style>
"""

# The pure numeric helpers and DOM controller share one namespace. Keeping the
# assets inline preserves file:// use on Windows without extra files or a server.
# Pure helpers are also exercised under Node.
SCRIPT = r"""
const ReportPlots = (() => {
  const finite = value => typeof value === 'number' && Number.isFinite(value);
  const profileReadoutHint = 'Move over the curve to inspect values.';
  function format(value) {
    if (value === 0) return '0';
    const magnitude = Math.abs(value);
    return magnitude < .001 || magnitude >= 10000
      ? value.toExponential(2).replace('e+', 'e') : Number(value.toPrecision(3)).toString();
  }

  function nearestZero(choices) {
    let nearest = null, distance = Infinity;
    for (const choice of choices) {
      const coordinates = choice.coordinates;
      if (!coordinates || !coordinates.length || !coordinates.every(finite)) continue;
      const candidate = Math.hypot(...coordinates);
      // Equal distances retain source order, so repeated clicks are stable.
      if (candidate < distance) { nearest = choice; distance = candidate; }
    }
    return nearest;
  }

  function addZeroButton(select, choices) {
    if (typeof select === 'string') select = document.getElementById(select);
    const available = new Set(Array.from(select.options, option => option.value));
    const nearest = nearestZero(choices.filter(choice => available.has(String(choice.value))));
    const button = document.createElement('button');
    button.id = `${select.id}Zero`;
    button.type = 'button'; button.className = 'report-zero-button'; button.textContent = 'Zero';
    button.disabled = nearest === null;
    button.title = nearest
      ? `Select zero or nearest available: (${nearest.coordinates.map(format).join(', ')})`
      : 'No coordinates are available for this selection';
    button.setAttribute('aria-controls', select.id);
    const label = select.closest('label');
    const wrapper = document.createElement('div'); wrapper.className = 'report-zero-control';
    const anchor = label || select;
    anchor.before(wrapper); wrapper.append(anchor, button);
    button.addEventListener('click', () => {
      if (!nearest) return;
      select.value = String(nearest.value);
      select.dispatchEvent(new Event('change', {bubbles:true}));
    });
    return button;
  }

  function meanOverX(rows) {
    // Matrices are [y][x]; each result is the mean of one full row, including zeros.
    if (!rows.length) return [];
    const width = rows[0].length;
    return rows.map(row => {
      if (row.length !== width) throw new Error('Heatmap rows must have equal widths');
      let sum = 0, count = 0;
      for (const value of row) {
        if (finite(value)) { sum += value; count += 1; }
      }
      return count ? sum / count : null;
    });
  }

  function averageProfiles(profiles) {
    if (!profiles.length) return [];
    const length = profiles[0].length;
    if (profiles.some(profile => profile.length !== length)) throw new Error('Profiles must have equal lengths');
    // Combine selected fields at each fixed Y, after averaging each field over X.
    return meanOverX(Array.from({length}, (_, index) => profiles.map(profile => profile[index])));
  }

  function extent(values) {
    let minimum = Infinity, maximum = -Infinity;
    for (const value of values) if (finite(value)) {
      minimum = Math.min(minimum, value); maximum = Math.max(maximum, value);
    }
    return minimum === Infinity ? null : [minimum, maximum];
  }

  function setAxesLegend(id, axes) {
    const anchor = document.getElementById(id);
    let legend = document.getElementById(`${id}Axes`);
    if (!legend) {
      legend = document.createElement('p'); legend.id = `${id}Axes`;
      legend.className = 'report-axes-legend'; anchor.after(legend);
    }
    const describe = (label, values) => {
      const range = extent(values || []);
      return label + (range ? `: ${format(range[0])} to ${format(range[1])}` : '');
    };
    legend.textContent = `Horizontal — ${describe(axes.xLabel, axes.xBounds || axes.xValues)}; increases right. ` +
      `Vertical — ${describe(axes.yLabel, axes.yBounds || axes.yValues)}; increases ${axes.yDirection || 'up'}.`;
    return legend;
  }

  function paddedExtent(values, includeZero = false) {
    let [minimum, maximum] = extent(values) || [0, 0];
    if (includeZero) { minimum = Math.min(0, minimum); maximum = Math.max(0, maximum); }
    if (minimum === maximum) {
      const padding = Math.abs(minimum) * .05 || 1;
      if (!includeZero || minimum !== 0) minimum -= padding;
      maximum += padding;
    }
    return [minimum, maximum];
  }

  function drawProfile(canvas, coordinates, values, coordinateLabel) {
    const context = canvas.getContext('2d');
    const margin = {left:100, right:28, top:24, bottom:64};
    const width = canvas.width - margin.left - margin.right;
    const height = canvas.height - margin.top - margin.bottom;
    const [xMin, xMax] = paddedExtent(coordinates);
    const [yMin, yMax] = paddedExtent(values, true);
    const screenX = value => margin.left + (value - xMin) / (xMax - xMin) * width;
    const screenY = value => margin.top + (yMax - value) / (yMax - yMin) * height;
    const tickText = (value, minimum, maximum) => {
      const tolerance = Math.max(Math.abs(minimum), Math.abs(maximum)) * Number.EPSILON * 8;
      return format(Math.abs(value) <= tolerance ? 0 : value);
    };
    context.fillStyle = '#0a1120'; context.fillRect(0, 0, canvas.width, canvas.height);
    context.font = '13px Segoe UI, sans-serif'; context.textBaseline = 'middle';
    context.lineWidth = 1;
    const tickIntervals = 4;
    for (let index = 0; index <= tickIntervals; index += 1) {
      const fraction = index / tickIntervals, x = margin.left + fraction * width, y = margin.top + fraction * height;
      context.strokeStyle = '#2a3d55'; context.beginPath();
      context.moveTo(x, margin.top); context.lineTo(x, margin.top + height);
      context.moveTo(margin.left, y); context.lineTo(margin.left + width, y); context.stroke();
      context.fillStyle = '#c5d6eb'; context.textAlign = 'center';
      context.fillText(tickText(xMin + fraction * (xMax - xMin), xMin, xMax), x, margin.top + height + 20);
      context.textAlign = 'right'; context.fillText(tickText(yMax - fraction * (yMax - yMin), yMin, yMax), margin.left - 10, y);
    }
    context.fillStyle = '#e1edfc'; context.textAlign = 'center';
    context.fillText(coordinateLabel, margin.left + width / 2, canvas.height - 14);
    context.save(); context.translate(17, margin.top + height / 2); context.rotate(-Math.PI / 2);
    context.fillText('Mean over X', 0, 0); context.restore();
    context.strokeStyle = '#75d5ff'; context.lineWidth = 2; context.beginPath();
    let connected = false, count = 0;
    values.forEach((value, index) => {
      if (!finite(value) || !finite(coordinates[index])) { connected = false; return; }
      const x = screenX(coordinates[index]), y = screenY(value);
      if (connected) context.lineTo(x, y); else context.moveTo(x, y);
      connected = true; count += 1;
    });
    context.stroke(); context.fillStyle = '#75d5ff';
    // Points keep a one-row heatmap, or a gap between defined runs, visible.
    values.forEach((value, index) => {
      if (!finite(value) || !finite(coordinates[index])) return;
      context.beginPath(); context.arc(screenX(coordinates[index]), screenY(value), 2.5, 0, 2 * Math.PI); context.fill();
    });
    if (!count) { context.fillStyle = '#c5d6eb'; context.fillText('No defined samples', margin.left + width / 2, margin.top + height / 2); }
    return {xMin, xMax, left:margin.left, width};
  }

  function updateProfileReadout(figure, clientX) {
    // Read current selection data, rather than closing over the first rendered field.
    const data = figure.profileData;
    const canvas = figure.querySelector('canvas');
    const readout = figure.querySelector('.report-profile-readout');
    const bounds = canvas.getBoundingClientRect();
    const canvasX = (clientX - bounds.left) * canvas.width / bounds.width;
    const fraction = (canvasX - data.geometry.left) / data.geometry.width;
    const target = data.geometry.xMin + Math.max(0, Math.min(1, fraction)) * (data.geometry.xMax - data.geometry.xMin);
    let closest = -1, distance = Infinity;
    data.coordinates.forEach((coordinate, index) => {
      if (finite(coordinate) && Math.abs(coordinate - target) < distance) {
        closest = index;
        distance = Math.abs(coordinate - target);
      }
    });
    if (closest >= 0) {
      const mean = finite(data.values[closest]) ? format(data.values[closest]) : 'undefined';
      readout.textContent = `${data.coordinateLabel}: ${format(data.coordinates[closest])} · Mean: ${mean} · ${data.valueLabel}`;
    }
  }

  function createProfileFigure(id, legend, profileParent) {
    const figure = document.createElement('figure');
    figure.id = `${id}Profile`;
    figure.className = 'report-profile';
    const title = document.createElement('figcaption');
    title.textContent = 'Average across X at each Y';
    const canvas = document.createElement('canvas');
    canvas.width = 760; canvas.height = 300;
    canvas.setAttribute('role', 'img');
    const description = document.createElement('p');
    const readout = document.createElement('p');
    readout.className = 'report-profile-readout';
    figure.append(title, canvas, description, readout);
    const parent = profileParent || legend.closest('article.card, section.card, .plot-column');
    if (parent) parent.appendChild(figure); else legend.after(figure);
    // Install listeners once; later field changes replace only profileData and the plot.
    canvas.addEventListener('mousemove', event => updateProfileReadout(figure, event.clientX));
    canvas.addEventListener('mouseleave', () => { readout.textContent = profileReadoutHint; });
    return figure;
  }

  /**
   * Refresh the coordinate caption and row-average plot for the heatmap element id.
   * Supply matrix[y][x], or meanValues with one precomputed mean per yValues entry.
   * An empty meanValues list represents an empty selection. Coordinate values are
   * sample centres; optional xBounds/yBounds describe the outer bitmap edges.
   * yDirection controls the bitmap caption only: profiles always plot mean versus Y.
   * Labels include units. profileParent optionally chooses where the figure appears.
   */
  function updateHeatmap(options) {
    const {id, yValues, xLabel, yLabel} = options;
    const values = options.meanValues ?? meanOverX(options.matrix);
    if (values.length && values.length !== yValues.length) {
      throw new Error('A profile must have one mean per Y coordinate');
    }
    const valueLabel = options.valueLabel.replace(/\.+$/, '');
    const legend = setAxesLegend(id, options);
    const figure = document.getElementById(`${id}Profile`) ||
      createProfileFigure(id, legend, options.profileParent);
    const canvas = figure.querySelector('canvas');
    canvas.setAttribute('aria-label', `Average over ${xLabel} versus ${yLabel}; ${valueLabel}`);
    figure.querySelector('p').textContent = `Arithmetic mean over ${xLabel} for each fixed ${yLabel}. ` +
      `${valueLabel}. Zeros are included; undefined samples are omitted. ` + (options.note || '');
    figure.querySelector('.report-profile-readout').textContent = profileReadoutHint;
    figure.profileData = {coordinates:yValues, values, coordinateLabel:yLabel, valueLabel,
      geometry:drawProfile(canvas, yValues, values, yLabel)};
  }

  return {nearestZero, addZeroButton, meanOverX, averageProfiles, setAxesLegend, updateHeatmap};
})();
"""
