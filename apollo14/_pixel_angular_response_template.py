"""Offline browser presentation for exact per-pixel sampled FOV response."""

from __future__ import annotations

HTML_TEMPLATE = r"""<!doctype html>
<html lang="en" data-apollo14-report-layout="__REPORT_LAYOUT_VERSION__">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Cache-Control" content="no-store, no-cache, must-revalidate">
<title>Sampled projector angles by detector pixel</title>
<style>
:root {
  color-scheme: dark;
  font-family: Inter, ui-sans-serif, system-ui, sans-serif;
  --background: #0c121b;
  --panel: #16202d;
  --panel-alt: #101925;
  --border: #30445c;
  --text: #edf3fb;
  --muted: #aebdd0;
  --accent: #72c7ff;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--background); color: var(--text); }
header {
  padding: 22px max(22px, calc((100vw - 1450px) / 2));
  border-bottom: 1px solid var(--border);
  background: #172433;
}
h1 { margin: 0 0 7px; font-size: clamp(1.4rem, 3vw, 2rem); }
h2 { margin: 0 0 14px; font-size: 1.08rem; }
p { color: var(--muted); line-height: 1.45; }
a { color: var(--accent); }
main { max-width: 1450px; margin: 0 auto; padding: 22px; display: grid; gap: 18px; }
.card { padding: 18px; border: 1px solid var(--border); border-radius: 10px; background: var(--panel); }
.links { display: flex; gap: 14px; flex-wrap: wrap; margin-top: 9px; }
.workspace { display: grid; grid-template-columns: minmax(480px, 660px) minmax(510px, 1fr); gap: 20px; align-items: start; }
.controls { display: flex; align-items: end; gap: 10px; flex-wrap: wrap; margin-bottom: 12px; }
label { display: grid; gap: 5px; color: var(--muted); font-size: .8rem; }
select, input, button {
  min-height: 36px; border: 1px solid #46617f; border-radius: 6px;
  background: #0d1723; color: var(--text); padding: 6px 9px; font: inherit;
}
button { cursor: pointer; background: #21374d; }
button:hover { background: #2a4865; }
.map-frame { display: grid; grid-template-columns: 38px minmax(0, 1fr); grid-template-rows: minmax(0, 1fr) 30px; gap: 4px; }
.y-axis { display: flex; flex-direction: column; justify-content: space-between; align-items: end; color: var(--muted); font-size: .73rem; padding: 2px 4px 2px 0; }
.x-axis { grid-column: 2; display: flex; justify-content: space-between; color: var(--muted); font-size: .73rem; }
.canvas-shell { position: relative; width: 100%; aspect-ratio: 1; border: 1px solid #60758e; background: #080d14; }
#detectorMap { display: block; width: 100%; height: 100%; cursor: crosshair; image-rendering: pixelated; }
.axis-title-x { text-align: center; color: var(--muted); font-size: .78rem; margin-top: -10px; }
.legend { display: flex; align-items: center; gap: 9px; margin-top: 7px; color: var(--muted); font-size: .78rem; }
.legend-gradient { flex: 1; height: 10px; border: 1px solid #4a6078; background: linear-gradient(90deg,#070b12,#24528b,#22a7a0,#f0c24d,#fff3c5); }
.stats { display: grid; grid-template-columns: repeat(auto-fit, minmax(145px, 1fr)); gap: 9px; margin-bottom: 14px; }
.stat { padding: 9px; border: 1px solid #2c4057; border-radius: 7px; background: var(--panel-alt); color: var(--muted); font-size: .78rem; }
.stat b { display: block; margin-top: 4px; color: var(--text); font-size: .96rem; }
.fov-grid { display: grid; gap: 7px; margin: 12px 0 18px; }
.angle-cell { min-height: 92px; padding: 9px; border: 2px solid #34495f; border-radius: 7px; background: #0b111a; color: var(--text); }
.angle-cell.illuminated { border-color: #65d596; }
.angle-cell .angle { display: block; font-weight: 700; font-size: .82rem; }
.angle-cell .flux { display: block; margin-top: 13px; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: .82rem; }
.angle-cell .field { display: block; margin-top: 6px; color: #d2deec; font-size: .72rem; overflow-wrap: anywhere; }
.table-scroll { max-height: 430px; overflow: auto; border: 1px solid #2e4259; border-radius: 7px; }
table { width: 100%; border-collapse: collapse; white-space: nowrap; font-size: .8rem; }
th, td { padding: 8px; border-bottom: 1px solid #293c52; text-align: right; }
th { position: sticky; top: 0; background: #1c2b3c; color: #bdcadb; }
th:nth-child(2), td:nth-child(2) { text-align: left; }
.yes { color: #74dfa2; font-weight: 700; }
.no { color: #8493a6; }
.note { margin: 10px 0 0; font-size: .85rem; }
@media (max-width: 1080px) {
  .workspace { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<header>
  <h1 id="title">Sampled projector angles by detector pixel</h1>
  <p id="subtitle"></p>
  <nav class="links">
    <a id="jsonLink" href="report.json">report JSON</a>
    <a id="sourceNpzLink" hidden>source NPZ</a>
    <a id="sourceMetadataLink" hidden>source metadata</a>
    <a id="sourceHtmlLink" hidden>source detector maps</a>
  </nav>
</header>
<main>
  <section class="card workspace">
    <div>
      <h2>Select a detector pixel</h2>
      <div class="controls">
        <label>Overview map
          <select id="mapMode">
            <option value="coverage">Illuminating angle count</option>
            <option value="total">Total sampled flux</option>
            <option value="maximum">Maximum single-angle flux</option>
          </select>
        </label>
        <label>x index <input id="xIndex" type="number" step="1"></label>
        <label>y index <input id="yIndex" type="number" step="1"></label>
        <button id="selectPixel" type="button">Select</button>
      </div>
      <div class="map-frame">
        <div class="y-axis"><span id="yMax"></span><span>detector y (mm)</span><span id="yMin"></span></div>
        <div class="canvas-shell"><canvas id="detectorMap" width="600" height="600"></canvas></div>
        <div class="x-axis"><span id="xMin"></span><span id="xMax"></span></div>
      </div>
      <div class="axis-title-x">detector x (mm)</div>
      <div class="legend"><span>0</span><div class="legend-gradient"></div><span id="legendMaximum"></span></div>
      <p class="note">Click the map to select a pixel. Local detector +y is displayed upward.</p>
    </div>
    <div>
      <h2>Exact sampled-angle response</h2>
      <div id="stats" class="stats"></div>
      <div id="fovGrid" class="fov-grid" aria-label="Sampled FOV angle flux grid"></div>
      <div class="controls">
        <button id="downloadPixel" type="button">Download selected pixel CSV</button>
      </div>
      <div class="table-scroll">
        <table>
          <thead><tr><th>Field</th><th>Source</th><th>FOV x (deg)</th><th>FOV y (deg)</th><th>Flux</th><th>% of max</th><th>Illuminates</th></tr></thead>
          <tbody id="responseRows"></tbody>
        </table>
      </div>
      <p class="note">Values are the stored Zemax detector flux for the sampled nominal source angles. Flux &gt; 0 means that sampled field illuminates the selected pixel. No angular interpolation is used.</p>
    </div>
  </section>
</main>
<script id="reportData" type="application/json">__PIXEL_ANGULAR_RESPONSE_DATA__</script>
<script>
const report = JSON.parse(document.getElementById('reportData').textContent);
const [fieldCount, pixelsY, pixelsX] = report.flux.shape;
const pixelCount = pixelsY * pixelsX;
const fieldByIndex = new Map(report.fields.map(field => [field.field_index, field]));

// Decode exact little-endian float64 values without relying on host endianness.
const encodedFlux = atob(report.flux.data_base64);
const fluxBytes = new Uint8Array(encodedFlux.length);
for (let index = 0; index < encodedFlux.length; index += 1) {
  fluxBytes[index] = encodedFlux.charCodeAt(index);
}
const fluxView = new DataView(fluxBytes.buffer);
delete report.flux.data_base64;

function fluxAt(fieldIndex, yIndex, xIndex) {
  const flatIndex = (fieldIndex * pixelsY + yIndex) * pixelsX + xIndex;
  return fluxView.getFloat64(flatIndex * 8, true);
}

// Overview arrays transpose the field-major cube into detector-pixel summaries.
const coverage = new Uint16Array(pixelCount);
const totalFlux = new Float64Array(pixelCount);
const maximumFlux = new Float64Array(pixelCount);
for (let fieldIndex = 0; fieldIndex < fieldCount; fieldIndex += 1) {
  for (let yIndex = 0; yIndex < pixelsY; yIndex += 1) {
    for (let xIndex = 0; xIndex < pixelsX; xIndex += 1) {
      const pixelIndex = yIndex * pixelsX + xIndex;
      const value = fluxAt(fieldIndex, yIndex, xIndex);
      if (value > 0) coverage[pixelIndex] += 1;
      totalFlux[pixelIndex] += value;
      maximumFlux[pixelIndex] = Math.max(maximumFlux[pixelIndex], value);
    }
  }
}
const overview = {
  coverage: {values: coverage, maximum: fieldCount, label: `${fieldCount} angles`},
  total: {values: totalFlux, maximum: Math.max(...totalFlux), label: null},
  maximum: {values: maximumFlux, maximum: Math.max(...maximumFlux), label: null},
};

let selectedX = report.initial_pixel.x_index;
let selectedY = report.initial_pixel.y_index;
const canvas = document.getElementById('detectorMap');
const context = canvas.getContext('2d', {alpha: false});

function compact(value, digits = 5) {
  const number = Number(value);
  if (!Number.isFinite(number)) return '—';
  if (number === 0) return '0';
  return Math.abs(number) >= 10000 || Math.abs(number) < .001
    ? number.toExponential(Math.max(1, digits - 1)).replace('e+', 'e')
    : Number(number.toPrecision(digits)).toString();
}

function exactFlux(value) {
  return Number(value) === 0 ? '0' : Number(value).toExponential(9).replace('e+', 'e');
}

function heatColor(unitValue) {
  const value = Math.max(0, Math.min(1, unitValue));
  const stops = [
    [7, 11, 18], [36, 82, 139], [34, 167, 160], [240, 194, 77], [255, 243, 197],
  ];
  const scaled = value * (stops.length - 1);
  const lower = Math.min(stops.length - 2, Math.floor(scaled));
  const amount = scaled - lower;
  const color = stops[lower].map((component, index) =>
    Math.round(component + amount * (stops[lower + 1][index] - component)));
  return `rgb(${color.join(',')})`;
}

function drawDetectorMap() {
  const mode = document.getElementById('mapMode').value;
  const data = overview[mode];
  const image = context.createImageData(pixelsX, pixelsY);
  for (let displayY = 0; displayY < pixelsY; displayY += 1) {
    const dataY = pixelsY - 1 - displayY;
    for (let xIndex = 0; xIndex < pixelsX; xIndex += 1) {
      const value = data.values[dataY * pixelsX + xIndex];
      const linear = data.maximum > 0 ? value / data.maximum : 0;
      const unitValue = mode === 'coverage' ? linear : Math.sqrt(linear);
      const match = heatColor(unitValue).match(/\d+/g).map(Number);
      const offset = (displayY * pixelsX + xIndex) * 4;
      image.data[offset] = match[0]; image.data[offset + 1] = match[1];
      image.data[offset + 2] = match[2]; image.data[offset + 3] = 255;
    }
  }
  const buffer = document.createElement('canvas');
  buffer.width = pixelsX; buffer.height = pixelsY;
  buffer.getContext('2d').putImageData(image, 0, 0);
  context.imageSmoothingEnabled = false;
  context.drawImage(buffer, 0, 0, canvas.width, canvas.height);

  const cellWidth = canvas.width / pixelsX;
  const cellHeight = canvas.height / pixelsY;
  const selectedCenterX = (selectedX + .5) * cellWidth;
  const selectedCenterY = (pixelsY - 1 - selectedY + .5) * cellHeight;
  context.save();
  context.strokeStyle = '#ff5c8a'; context.lineWidth = 1;
  context.setLineDash([5, 5]);
  context.beginPath();
  context.moveTo(selectedCenterX, 0); context.lineTo(selectedCenterX, canvas.height);
  context.moveTo(0, selectedCenterY); context.lineTo(canvas.width, selectedCenterY);
  context.stroke();
  context.setLineDash([]); context.strokeStyle = '#ffffff'; context.lineWidth = 2;
  context.strokeRect(
    selectedX * cellWidth,
    (pixelsY - 1 - selectedY) * cellHeight,
    Math.max(cellWidth, 3),
    Math.max(cellHeight, 3),
  );
  context.restore();
  document.getElementById('legendMaximum').textContent = data.label || compact(data.maximum);
}

function selectedResponses() {
  return report.fields.map(field => ({
    field,
    flux: fluxAt(field.field_index, selectedY, selectedX),
  }));
}

function addStat(label, value) {
  const item = document.createElement('div'); item.className = 'stat';
  const caption = document.createElement('span'); caption.textContent = label;
  const result = document.createElement('b'); result.textContent = value;
  item.append(caption, result); document.getElementById('stats').appendChild(item);
}

function updateResponse() {
  const responses = selectedResponses();
  const maximum = Math.max(...responses.map(item => item.flux));
  const total = responses.reduce((sum, item) => sum + item.flux, 0);
  const illuminated = responses.filter(item => item.flux > 0).length;
  const xMm = report.pixel_x_center_mm[selectedX];
  const yMm = report.pixel_y_center_mm[selectedY];

  document.getElementById('xIndex').value = selectedX;
  document.getElementById('yIndex').value = selectedY;
  const stats = document.getElementById('stats'); stats.replaceChildren();
  addStat('Pixel index (x, y)', `${selectedX}, ${selectedY}`);
  addStat('Pixel center (x, y mm)', `${compact(xMm)}, ${compact(yMm)}`);
  addStat('Illuminating sampled angles', `${illuminated} of ${fieldCount}`);
  addStat('Total sampled flux', exactFlux(total));
  addStat('Maximum angle flux', exactFlux(maximum));

  const fovGrid = document.getElementById('fovGrid'); fovGrid.replaceChildren();
  fovGrid.style.gridTemplateColumns = `repeat(${report.fov.x_deg.length}, minmax(120px, 1fr))`;
  for (let yGrid = report.fov.y_deg.length - 1; yGrid >= 0; yGrid -= 1) {
    for (let xGrid = 0; xGrid < report.fov.x_deg.length; xGrid += 1) {
      const fieldIndex = report.fov.field_index_by_y_x[yGrid][xGrid];
      const field = fieldByIndex.get(fieldIndex);
      const value = fluxAt(fieldIndex, selectedY, selectedX);
      const cell = document.createElement('div');
      cell.className = `angle-cell${value > 0 ? ' illuminated' : ''}`;
      const intensity = maximum > 0 ? Math.sqrt(value / maximum) : 0;
      cell.style.background = `linear-gradient(rgba(10,17,26,${.2 + .72 * (1 - intensity)}), rgba(10,17,26,${.2 + .72 * (1 - intensity)})), ${heatColor(intensity)}`;
      const angle = document.createElement('span'); angle.className = 'angle';
      angle.textContent = `x ${compact(field.fov_x_deg)}°, y ${compact(field.fov_y_deg)}°`;
      const flux = document.createElement('span'); flux.className = 'flux'; flux.textContent = exactFlux(value);
      const name = document.createElement('span'); name.className = 'field'; name.textContent = field.source_label;
      cell.append(angle, flux, name); fovGrid.appendChild(cell);
    }
  }

  const tbody = document.getElementById('responseRows'); tbody.replaceChildren();
  responses.forEach(({field, flux}) => {
    const row = document.createElement('tr');
    const values = [
      field.field_index,
      field.source_label,
      compact(field.fov_x_deg),
      compact(field.fov_y_deg),
      exactFlux(flux),
      maximum > 0 ? `${compact(100 * flux / maximum, 5)}%` : '—',
    ];
    values.forEach(value => {
      const cell = document.createElement('td'); cell.textContent = value; row.appendChild(cell);
    });
    const status = document.createElement('td');
    status.textContent = flux > 0 ? 'Yes' : 'No'; status.className = flux > 0 ? 'yes' : 'no';
    row.appendChild(status); tbody.appendChild(row);
  });
  drawDetectorMap();
}

function selectPixel(xIndex, yIndex) {
  const x = Number(xIndex); const y = Number(yIndex);
  if (!Number.isInteger(x) || !Number.isInteger(y) || x < 0 || x >= pixelsX || y < 0 || y >= pixelsY) {
    window.alert(`Pixel indices must be integers: x 0..${pixelsX - 1}, y 0..${pixelsY - 1}.`);
    return;
  }
  selectedX = x; selectedY = y; updateResponse();
}

canvas.addEventListener('click', event => {
  const rectangle = canvas.getBoundingClientRect();
  const xIndex = Math.min(pixelsX - 1, Math.floor((event.clientX - rectangle.left) / rectangle.width * pixelsX));
  const displayY = Math.min(pixelsY - 1, Math.floor((event.clientY - rectangle.top) / rectangle.height * pixelsY));
  selectPixel(xIndex, pixelsY - 1 - displayY);
});
document.getElementById('selectPixel').addEventListener('click', () =>
  selectPixel(document.getElementById('xIndex').value, document.getElementById('yIndex').value));
document.getElementById('mapMode').addEventListener('change', drawDetectorMap);

document.getElementById('downloadPixel').addEventListener('click', () => {
  const header = ['field_index','source_label','fov_x_deg','fov_y_deg','flux','illuminates'];
  const lines = [header.join(',')];
  selectedResponses().forEach(({field, flux}) => {
    const label = `"${field.source_label.replaceAll('"', '""')}"`;
    lines.push([field.field_index,label,field.fov_x_deg,field.fov_y_deg,flux,flux > 0].join(','));
  });
  const blob = new Blob([`${lines.join('\n')}\n`], {type:'text/csv'});
  const url = URL.createObjectURL(blob); const link = document.createElement('a');
  link.href = url; link.download = `pixel_x_${selectedX}_y_${selectedY}_angular_response.csv`;
  link.click(); URL.revokeObjectURL(url);
});

function configurePage() {
  document.title = report.title; document.getElementById('title').textContent = report.title;
  document.getElementById('subtitle').textContent = `${pixelsX} × ${pixelsY} detector pixels · ${fieldCount} independently traced nominal projector angles · exact stored flux, no interpolation`;
  document.getElementById('xIndex').min = 0; document.getElementById('xIndex').max = pixelsX - 1;
  document.getElementById('yIndex').min = 0; document.getElementById('yIndex').max = pixelsY - 1;
  document.getElementById('xMin').textContent = compact(report.detector.x_bounds_mm[0]);
  document.getElementById('xMax').textContent = compact(report.detector.x_bounds_mm[1]);
  document.getElementById('yMin').textContent = compact(report.detector.y_bounds_mm[0]);
  document.getElementById('yMax').textContent = compact(report.detector.y_bounds_mm[1]);
  [['sourceNpzLink','source_npz'],['sourceMetadataLink','source_metadata'],['sourceHtmlLink','source_detector_html']].forEach(([id,key]) => {
    if (report.files[key]) { const link = document.getElementById(id); link.href = report.files[key]; link.hidden = false; }
  });
}

configurePage(); updateResponse();
</script>
</body>
</html>
"""


__all__ = ["HTML_TEMPLATE"]
