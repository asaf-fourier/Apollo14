"""Offline presentation for spatial eyebox hit-intensity areas."""

from __future__ import annotations

HTML_TEMPLATE = r"""<!doctype html>
<html lang="en" data-apollo14-report-layout="__REPORT_LAYOUT_VERSION__">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Cache-Control" content="no-store, no-cache, must-revalidate">
<title>Hit intensity on the eyebox</title>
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
  --pass: #71e5a5;
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--background); color: var(--text); }
header {
  padding: 22px max(22px, calc((100vw - 1450px) / 2));
  border-bottom: 1px solid var(--border);
  background: #172433;
}
h1 { margin: 0 0 7px; font-size: clamp(1.45rem, 3vw, 2.1rem); }
h2 { margin: 0 0 13px; font-size: 1.08rem; }
p { color: var(--muted); line-height: 1.5; }
a { color: var(--accent); }
main { max-width: 1800px; margin: 0 auto; padding: 22px; display: grid; gap: 18px; }
.card { padding: 18px; border: 1px solid var(--border); border-radius: 10px; background: var(--panel); }
.links { display: flex; gap: 14px; flex-wrap: wrap; margin-top: 9px; }
.controls { display: grid; grid-template-columns: minmax(280px, 1.15fr) minmax(180px, .55fr) minmax(390px, 1.8fr); gap: 18px; align-items: end; }
label { display: grid; gap: 6px; color: var(--muted); font-size: .8rem; }
select, button {
  min-height: 36px; border: 1px solid #46617f; border-radius: 6px;
  background: #0d1723; color: var(--text); padding: 6px 10px; font: inherit;
}
button { cursor: pointer; background: #21374d; }
button:hover { background: #2a4865; }
.range-row { display: grid; grid-template-columns: auto minmax(180px, 1fr) auto auto; gap: 9px; align-items: center; }
input[type="range"] { width: 100%; accent-color: var(--pass); }
output { min-width: 8rem; color: var(--pass); font-weight: 750; text-align: right; }
.hint { margin: 9px 0 0; font-size: .8rem; }
.angle-explanations { display: grid; grid-template-columns: repeat(4,minmax(190px,1fr)); gap: 10px; }
.angle-explanation { padding: 11px; border: 1px solid #2c4057; border-radius: 7px; background: var(--panel-alt); color: var(--muted); font-size: .82rem; line-height: 1.45; }
.angle-explanation strong { display: block; margin-bottom: 5px; color: var(--text); font-size: .9rem; }
.workspace { display: grid; grid-template-columns: repeat(2,minmax(460px,1fr)) minmax(280px,.55fr); gap: 18px; align-items: start; }
.map-shell { position: relative; border: 1px solid #2d4259; border-radius: 8px; background: #090f17; overflow: hidden; }
.map-canvas { display: block; width: 100%; height: auto; cursor: crosshair; }
.readout { min-height: 1.55rem; margin: 10px 0 0; color: #d9e5f3; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: .82rem; }
.scale { display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: 9px; color: var(--muted); font-size: .78rem; }
.scale-gradient { height: 11px; border: 1px solid #4a6078; background: linear-gradient(90deg,#0a1220,#17395c,#196f8b,#2ca88d,#d8c954,#fff0a0); }
.angle-scale-gradient { background: linear-gradient(90deg,#34207f,#2367ae,#24a0a1,#70c570,#e2c84b,#f0783c); }
.unavailable { min-height: 250px; display: grid; place-items: center; padding: 35px; border: 1px dashed #486079; border-radius: 8px; background: #0d1621; text-align: center; color: var(--muted); }
.unavailable[hidden] { display: none; }
.stats { display: grid; gap: 9px; }
.stat { padding: 10px; border: 1px solid #2c4057; border-radius: 7px; background: var(--panel-alt); color: var(--muted); font-size: .78rem; }
.stat b { display: block; margin-top: 5px; color: var(--text); font-size: .95rem; overflow-wrap: anywhere; }
.table-tools { display: flex; align-items: center; justify-content: space-between; gap: 15px; flex-wrap: wrap; margin-bottom: 12px; }
.table-tools p { margin: 0; font-size: .84rem; }
.table-scroll { max-height: 500px; overflow: auto; border: 1px solid #2e4259; border-radius: 7px; }
table { width: 100%; border-collapse: collapse; white-space: nowrap; font-size: .81rem; }
th, td { padding: 9px; border-bottom: 1px solid #293c52; text-align: right; }
th { position: sticky; top: 0; z-index: 1; background: #1c2b3c; color: #bdcadb; }
th:nth-child(2), td:nth-child(2) { text-align: left; }
tr.qualifies { background: #143123; }
tr.no-area { color: #7e8fa3; }
tr.selected { outline: 2px solid var(--accent); outline-offset: -2px; }
tbody tr { cursor: pointer; }
.yes { color: var(--pass); font-weight: 750; }
.no { color: #8c9bae; }
.note { margin: 10px 0 0; font-size: .82rem; }
@media (max-width: 1450px) {
  .workspace { grid-template-columns: repeat(2,minmax(420px,1fr)); }
  .stats-card { grid-column: 1 / -1; }
  .stats { grid-template-columns: repeat(4,minmax(140px,1fr)); }
  .angle-explanations { grid-template-columns: repeat(2,minmax(190px,1fr)); }
}
@media (max-width: 1080px) {
  .controls { grid-template-columns: 1fr 1fr; }
  .threshold-control { grid-column: 1 / -1; }
  .workspace { grid-template-columns: 1fr; }
  .stats-card { grid-column: auto; }
  .stats { grid-template-columns: repeat(3,minmax(140px,1fr)); }
}
@media (max-width: 680px) {
  main { padding: 12px; }
  .card { padding: 13px; }
  .controls { grid-template-columns: 1fr; }
  .threshold-control { grid-column: auto; }
  .range-row { grid-template-columns: auto 1fr auto; }
  output { grid-column: 1 / -1; text-align: left; }
  .stats { grid-template-columns: 1fr; }
  .angle-explanations { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<header>
  <h1 id="title">Hit intensity on the eyebox</h1>
  <p id="subtitle"></p>
  <nav class="links">
    <a href="report.json">report JSON</a>
    <a href="angle_hits.csv">angle summary CSV</a>
    <a id="sourceNpzLink" hidden>source NPZ</a>
    <a id="sourceMetadataLink" hidden>source metadata</a>
    <a id="sourceHtmlLink" hidden>source eyebox maps</a>
    <a id="incidenceSourceLink" hidden>incidence-angle source</a>
  </nav>
</header>
<main>
  <section class="card">
    <div class="controls">
      <label>Intensity layer
        <select id="layerSelect"><option value="all">All angles — strongest hit at each position</option></select>
      </label>
      <label>Intensity values
        <select id="intensityUnits">
          <option value="relative" selected>Relative (%)</option>
          <option value="absolute">Absolute local mean flux</option>
        </select>
      </label>
      <div class="threshold-control">
        <label for="threshold">Minimum hit intensity</label>
        <div class="range-row">
          <button id="decreaseThreshold" type="button" aria-label="Decrease threshold by five percent">−5%</button>
          <input id="threshold" type="range" min="0" max="100" step="5" value="50"
            list="thresholdTicks" aria-label="Minimum hit intensity relative to the global maximum">
          <button id="increaseThreshold" type="button" aria-label="Increase threshold by five percent">+5%</button>
          <output id="thresholdValue" for="threshold">50%</output>
        </div>
        <datalist id="thresholdTicks"><option value="0"><option value="25"><option value="50"><option value="75"><option value="100"></datalist>
      </div>
    </div>
    <p class="hint">The threshold uses the strongest locally averaged hit intensity as 100%. Move the slider, use arrow keys, or scroll over it; every step is 5%.</p>
  </section>

  <section class="card">
    <h2>How to read the angles</h2>
    <div class="angle-explanations">
      <div class="angle-explanation"><strong>Projector FOV x and y</strong>These are the two sampled source-field coordinates. They identify the projector direction and are distinct from incidence at the eyebox.</div>
      <div class="angle-explanation"><strong>Nominal incidence angle</strong>The angle between the intended-path arrival direction and the eyebox surface normal. Zero degrees is perpendicular; a larger value is more oblique. One nominal value is stored per collimated field.</div>
      <div class="angle-explanation"><strong>All-angles view</strong>The intensity map shows the strongest field at each position. The incidence map shows the intensity-weighted mean of the fields that reach that position.</div>
      <div class="angle-explanation"><strong>Intensity threshold</strong>The percentage is relative to the largest local mean intensity anywhere in the sweep. It selects the bright qualifying area; it does not alter a field's nominal angle.</div>
    </div>
  </section>

  <section class="workspace">
    <article class="card">
      <h2>Eyebox hit-intensity areas</h2>
      <div class="map-shell"><canvas class="map-canvas" id="eyeboxMap" width="820" height="760" aria-label="Eyebox hit intensity in millimetres"></canvas></div>
      <div id="hoverReadout" class="readout">Move over the map to inspect position and intensity.</div>
      <div class="scale"><span id="scaleMinimum">0%</span><div class="scale-gradient"></div><span id="scaleMaximum">100%</span></div>
      <p class="note">The bright heatmap area meets the selected minimum; lower intensity remains dimly visible. Choose an angle layer to inspect its area separately.</p>
    </article>
    <article class="card" id="incidenceCard">
      <h2>Nominal incidence angle to the eyebox normal</h2>
      <div id="incidenceUnavailable" class="unavailable" hidden></div>
      <div id="incidenceContent">
        <div class="map-shell"><canvas class="map-canvas" id="incidenceMap" width="820" height="760" aria-label="Incidence angle relative to the eyebox normal in degrees"></canvas></div>
        <div id="incidenceReadout" class="readout">Move over the map to inspect position and incidence angle.</div>
        <div class="scale"><span id="angleScaleMinimum"></span><div class="scale-gradient angle-scale-gradient"></div><span id="angleScaleMaximum"></span></div>
        <p class="note">Flux-weighted nominal intended-path angle. The selected intensity threshold controls the bright area.</p>
      </div>
    </article>
    <aside class="card stats-card">
      <h2>Current view</h2>
      <div id="stats" class="stats"></div>
    </aside>
  </section>

  <section class="card">
    <div class="table-tools">
      <div>
        <h2>Threshold area by sampled angle</h2>
        <p>Click a row to show that angle's continuous eyebox intensity map.</p>
      </div>
      <button id="downloadAreas" type="button">Download current areas CSV</button>
    </div>
    <div class="table-scroll">
      <table>
        <thead><tr><th>Field</th><th>Source</th><th>FOV x (deg)</th><th>FOV y (deg)</th><th>Nominal incidence (deg)</th>
          <th id="peakHeading">Peak intensity</th><th>Pixels ≥ threshold</th><th>Area (mm²)</th>
          <th>Eyebox area</th><th>Status</th></tr></thead>
        <tbody id="angleRows"></tbody>
      </table>
    </div>
    <p class="note">Intensity is the local mean over the recorded spatial window. The plot interpolates between pixel centres; numeric areas use the exported detector pixel cells.</p>
  </section>
</main>
<script id="reportData" type="application/json">__EYEBOX_HIT_ANGLE_DATA__</script>
<script>
const report = JSON.parse(document.getElementById('reportData').textContent);
const [fieldCount,pixelsY,pixelsX] = report.intensity.shape;
const pixelCount = pixelsY * pixelsX;
const globalMaximum = report.summary.maximum_spatial_intensity;
const incidence = report.incidence_angle;
const fieldIncidenceAngles = incidence.available
  ? Float64Array.from(incidence.values_by_field_deg)
  : null;
const incidenceMinimum = incidence.available ? incidence.minimum_deg : 0;
const incidenceMaximum = incidence.available ? incidence.maximum_deg : 1;
const fieldColors = ['#ff5c7c','#f5a33b','#f4dc54','#65d68a','#4dd7cf','#4fa8ff','#8075ed','#c66ae8','#ff72be'];
const thresholdInput = document.getElementById('threshold');
const layerSelect = document.getElementById('layerSelect');
const intensityUnits = document.getElementById('intensityUnits');

// Decode exact little-endian float64 field/y/x values once for map interaction.
const encodedFlux = atob(report.intensity.data_base64);
const encodedBytes = new Uint8Array(encodedFlux.length);
for(let index=0;index<encodedFlux.length;index+=1) encodedBytes[index]=encodedFlux.charCodeAt(index);
const encodedView = new DataView(encodedBytes.buffer);
const flux = new Float64Array(fieldCount*pixelCount);
for(let index=0;index<flux.length;index+=1) flux[index]=encodedView.getFloat64(index*8,true);
delete report.intensity.data_base64;

const maximumByPixel = new Float64Array(pixelCount);
const strongestFieldByPixel = new Int16Array(pixelCount); strongestFieldByPixel.fill(-1);
for(let fieldIndex=0;fieldIndex<fieldCount;fieldIndex+=1){
  const offset=fieldIndex*pixelCount;
  for(let pixelIndex=0;pixelIndex<pixelCount;pixelIndex+=1){
    const value=flux[offset+pixelIndex];
    if(value>maximumByPixel[pixelIndex]){maximumByPixel[pixelIndex]=value;strongestFieldByPixel[pixelIndex]=fieldIndex;}
  }
}

const canvas=document.getElementById('eyeboxMap');
const context=canvas.getContext('2d',{alpha:false});
const incidenceCanvas=document.getElementById('incidenceMap');
const incidenceContext=incidenceCanvas.getContext('2d',{alpha:false});
let geometry=null,incidenceGeometry=null,currentIncidenceValues=null;

function compact(value,digits=5){
  const number=Number(value); if(!Number.isFinite(number))return '—'; if(number===0)return '0';
  return Math.abs(number)>=10000||Math.abs(number)<.001
    ?number.toExponential(Math.max(1,digits-1)).replace('e+','e')
    :Number(number.toPrecision(digits)).toString();
}
function exactFlux(value){return Number(value)===0?'0':Number(value).toExponential(9).replace('e+','e');}
function angleText(value){const number=Math.abs(Number(value))<1e-12?0:Number(value);return `${compact(number)}°`;}
function layerFieldIndex(){return layerSelect.value==='all'?null:Number(layerSelect.value);}
function layerValues(fieldIndex=layerFieldIndex()){
  return fieldIndex===null?maximumByPixel:flux.subarray(fieldIndex*pixelCount,(fieldIndex+1)*pixelCount);
}
function incidenceValues(fieldIndex=layerFieldIndex()){
  const values=new Float64Array(pixelCount);values.fill(Number.NaN);
  if(!incidence.available)return values;
  if(fieldIndex!==null){
    const intensity=layerValues(fieldIndex),angle=fieldIncidenceAngles[fieldIndex];
    for(let pixelIndex=0;pixelIndex<pixelCount;pixelIndex+=1)if(intensity[pixelIndex]>0)values[pixelIndex]=angle;
    return values;
  }
  const weight=new Float64Array(pixelCount);
  for(let field=0;field<fieldCount;field+=1){
    const offset=field*pixelCount,angle=fieldIncidenceAngles[field];
    for(let pixelIndex=0;pixelIndex<pixelCount;pixelIndex+=1){
      const intensity=flux[offset+pixelIndex];
      if(intensity<=0)continue;
      values[pixelIndex]=Number.isFinite(values[pixelIndex])?values[pixelIndex]+intensity*angle:intensity*angle;
      weight[pixelIndex]+=intensity;
    }
  }
  for(let pixelIndex=0;pixelIndex<pixelCount;pixelIndex+=1)if(weight[pixelIndex]>0)values[pixelIndex]/=weight[pixelIndex];
  return values;
}
function thresholdAbsolute(){return globalMaximum*Number(thresholdInput.value)/100;}
function fieldSample(fieldIndex){return report.samples.find(sample=>sample.field_index===fieldIndex);}
function displayIntensity(value){
  return intensityUnits.value==='relative'
    ?`${compact(globalMaximum>0?100*value/globalMaximum:0,5)}%`
    :exactFlux(value);
}

function incidenceStatistics(angles,intensities,threshold){
  let minimum=Infinity,maximum=-Infinity,weightedSum=0,weight=0,pixels=0;
  for(let pixelIndex=0;pixelIndex<pixelCount;pixelIndex+=1){
    const angle=angles[pixelIndex],intensity=intensities[pixelIndex];
    if(!Number.isFinite(angle)||intensity<=0||intensity+1e-20<threshold)continue;
    minimum=Math.min(minimum,angle);maximum=Math.max(maximum,angle);
    weightedSum+=angle*intensity;weight+=intensity;pixels+=1;
  }
  return {pixels,minimum:pixels?minimum:null,maximum:pixels?maximum:null,mean:weight>0?weightedSum/weight:null};
}

function areaStatistics(values,threshold){
  let pixels=0,area=0,minX=Infinity,maxX=-Infinity,minY=Infinity,maxY=-Infinity;
  for(let y=0;y<pixelsY;y+=1){
    const height=report.pixel_y_edges_mm[y+1]-report.pixel_y_edges_mm[y];
    for(let x=0;x<pixelsX;x+=1){
      if(values[y*pixelsX+x]+1e-20<threshold)continue;
      const width=report.pixel_x_edges_mm[x+1]-report.pixel_x_edges_mm[x];
      pixels+=1;area+=width*height;
      minX=Math.min(minX,report.pixel_x_edges_mm[x]);maxX=Math.max(maxX,report.pixel_x_edges_mm[x+1]);
      minY=Math.min(minY,report.pixel_y_edges_mm[y]);maxY=Math.max(maxY,report.pixel_y_edges_mm[y+1]);
    }
  }
  const detectorArea=(report.detector.x_bounds_mm[1]-report.detector.x_bounds_mm[0])*(report.detector.y_bounds_mm[1]-report.detector.y_bounds_mm[0]);
  return {pixels,area,percent:detectorArea>0?100*area/detectorArea:0,bounds:pixels?{minX,maxX,minY,maxY}:null};
}

function niceTicks(minimum,maximum,target=6){
  const rough=(maximum-minimum)/target; const exponent=10**Math.floor(Math.log10(rough));
  const step=[1,2,2.5,5,10].map(value=>value*exponent).reduce((best,value)=>Math.abs(value-rough)<Math.abs(best-rough)?value:best);
  const values=[];for(let value=Math.ceil(minimum/step)*step,n=0;value<=maximum+step*1e-8&&n<30;value+=step,n+=1)values.push(Math.abs(value)<1e-12?0:value);
  return values;
}

function heatColor(unitValue){
  const value=Math.max(0,Math.min(1,unitValue));
  const stops=[[10,18,32],[23,57,92],[25,111,139],[44,168,141],[216,201,84],[255,240,160]];
  const scaled=value*(stops.length-1),lower=Math.min(stops.length-2,Math.floor(scaled)),amount=scaled-lower;
  return stops[lower].map((component,index)=>Math.round(component+amount*(stops[lower+1][index]-component)));
}

function angleColor(unitValue){
  const value=Math.max(0,Math.min(1,unitValue));
  const stops=[[52,32,127],[35,103,174],[36,160,161],[112,197,112],[226,200,75],[240,120,60]];
  const scaled=value*(stops.length-1),lower=Math.min(stops.length-2,Math.floor(scaled)),amount=scaled-lower;
  return stops[lower].map((component,index)=>Math.round(component+amount*(stops[lower+1][index]-component)));
}

function mapGeometry(mapCanvas){
  const width=mapCanvas.width,height=mapCanvas.height,left=82,right=28,top=27,bottom=82;
  const [minX,maxX]=report.detector.x_bounds_mm,[minY,maxY]=report.detector.y_bounds_mm;
  const scale=Math.min((width-left-right)/(maxX-minX),(height-top-bottom)/(maxY-minY));
  const plotWidth=(maxX-minX)*scale,plotHeight=(maxY-minY)*scale;
  const x0=left+(width-left-right-plotWidth)/2,y0=top+(height-top-bottom-plotHeight)/2;
  return {width,height,minX,maxX,minY,maxY,scale,x0,y0,plotWidth,plotHeight,
    xScreen:x=>x0+(x-minX)*scale,yScreen:y=>y0+plotHeight-(y-minY)*scale};
}

function drawAxes(mapContext,g){
  mapContext.save();mapContext.strokeStyle='#53677d';mapContext.lineWidth=1;mapContext.strokeRect(g.x0,g.y0,g.plotWidth,g.plotHeight);
  mapContext.font='13px Segoe UI, sans-serif';mapContext.fillStyle='#adbdcf';mapContext.textAlign='center';mapContext.textBaseline='top';
  niceTicks(g.minX,g.maxX).forEach(value=>{const x=g.xScreen(value);mapContext.strokeStyle='#26384b';mapContext.beginPath();mapContext.moveTo(x,g.y0);mapContext.lineTo(x,g.y0+g.plotHeight);mapContext.stroke();mapContext.fillText(compact(value),x,g.y0+g.plotHeight+10);});
  mapContext.textAlign='right';mapContext.textBaseline='middle';
  niceTicks(g.minY,g.maxY).forEach(value=>{const y=g.yScreen(value);mapContext.strokeStyle='#26384b';mapContext.beginPath();mapContext.moveTo(g.x0,y);mapContext.lineTo(g.x0+g.plotWidth,y);mapContext.stroke();mapContext.fillText(compact(value),g.x0-10,y);});
  mapContext.fillStyle='#dce6f2';mapContext.font='600 15px Segoe UI, sans-serif';mapContext.textAlign='center';mapContext.textBaseline='bottom';mapContext.fillText('Eyebox x (mm)',g.x0+g.plotWidth/2,g.height-9);
  mapContext.save();mapContext.translate(18,g.y0+g.plotHeight/2);mapContext.rotate(-Math.PI/2);mapContext.fillText('Eyebox y (mm)',0,0);mapContext.restore();mapContext.restore();
}

function drawHeatmap(mapContext,values,threshold,g){
  const image=document.createElement('canvas');image.width=pixelsX;image.height=pixelsY;
  const imageContext=image.getContext('2d'),pixels=imageContext.createImageData(pixelsX,pixelsY);
  for(let displayY=0;displayY<pixelsY;displayY+=1){
    const dataY=pixelsY-1-displayY;
    for(let x=0;x<pixelsX;x+=1){
      const value=values[dataY*pixelsX+x],unit=globalMaximum>0?value/globalMaximum:0;
      const color=heatColor(unit),factor=value+1e-20>=threshold?1:.18,offset=(displayY*pixelsX+x)*4;
      pixels.data[offset]=Math.round(color[0]*factor);pixels.data[offset+1]=Math.round(color[1]*factor);
      pixels.data[offset+2]=Math.round(color[2]*factor);pixels.data[offset+3]=255;
    }
  }
  imageContext.putImageData(pixels,0,0);mapContext.save();mapContext.imageSmoothingEnabled=true;
  mapContext.drawImage(image,g.x0,g.y0,g.plotWidth,g.plotHeight);mapContext.restore();
}

function edgeIntersection(x0,y0,v0,x1,y1,v1,threshold){
  const amount=v1===v0?.5:Math.max(0,Math.min(1,(threshold-v0)/(v1-v0)));
  return [x0+(x1-x0)*amount,y0+(y1-y0)*amount];
}
function drawContour(mapContext,values,threshold,color,lineWidth,g){
  if(threshold<=0)return;
  mapContext.save();mapContext.strokeStyle=color;mapContext.lineWidth=lineWidth;mapContext.globalAlpha=.95;mapContext.beginPath();
  for(let y=0;y<pixelsY-1;y+=1){for(let x=0;x<pixelsX-1;x+=1){
    const p=[
      [report.pixel_x_center_mm[x],report.pixel_y_center_mm[y],values[y*pixelsX+x]],
      [report.pixel_x_center_mm[x+1],report.pixel_y_center_mm[y],values[y*pixelsX+x+1]],
      [report.pixel_x_center_mm[x+1],report.pixel_y_center_mm[y+1],values[(y+1)*pixelsX+x+1]],
      [report.pixel_x_center_mm[x],report.pixel_y_center_mm[y+1],values[(y+1)*pixelsX+x]],
    ];
    const intersections=[];
    [[0,1],[1,2],[2,3],[3,0]].forEach(([a,b])=>{
      const crosses=(p[a][2]<threshold&&p[b][2]>=threshold)||(p[b][2]<threshold&&p[a][2]>=threshold);
      if(crosses)intersections.push(edgeIntersection(p[a][0],p[a][1],p[a][2],p[b][0],p[b][1],p[b][2],threshold));
    });
    for(let index=0;index+1<intersections.length;index+=2){const a=intersections[index],b=intersections[index+1];mapContext.moveTo(g.xScreen(a[0]),g.yScreen(a[1]));mapContext.lineTo(g.xScreen(b[0]),g.yScreen(b[1]));}
  }}
  mapContext.stroke();mapContext.restore();
}

function drawMap(){
  geometry=mapGeometry(canvas);const values=layerValues(),threshold=thresholdAbsolute();
  context.fillStyle='#090f17';context.fillRect(0,0,canvas.width,canvas.height);drawAxes(context,geometry);drawHeatmap(context,values,threshold,geometry);
  const selected=layerFieldIndex();
  drawContour(
    context,
    values,
    threshold,
    selected===null?'#ffffff':fieldColors[selected%fieldColors.length],
    2.2,
    geometry,
  );
  context.strokeStyle='#8ca0b6';context.lineWidth=1;context.strokeRect(geometry.x0,geometry.y0,geometry.plotWidth,geometry.plotHeight);
}

function drawIncidenceMap(){
  if(!incidence.available)return;
  incidenceGeometry=mapGeometry(incidenceCanvas);
  const angles=incidenceValues(),intensities=layerValues(),threshold=thresholdAbsolute();
  currentIncidenceValues=angles;
  const image=document.createElement('canvas');image.width=pixelsX;image.height=pixelsY;
  const imageContext=image.getContext('2d'),pixels=imageContext.createImageData(pixelsX,pixelsY);
  const angleRange=Math.max(incidenceMaximum-incidenceMinimum,1e-12);
  for(let displayY=0;displayY<pixelsY;displayY+=1){
    const dataY=pixelsY-1-displayY;
    for(let x=0;x<pixelsX;x+=1){
      const pixelIndex=dataY*pixelsX+x,angle=angles[pixelIndex],intensity=intensities[pixelIndex];
      const color=Number.isFinite(angle)?angleColor((angle-incidenceMinimum)/angleRange):[9,15,23];
      const factor=intensity>0&&intensity+1e-20>=threshold?1:.18,offset=(displayY*pixelsX+x)*4;
      pixels.data[offset]=Math.round(color[0]*factor);pixels.data[offset+1]=Math.round(color[1]*factor);
      pixels.data[offset+2]=Math.round(color[2]*factor);pixels.data[offset+3]=255;
    }
  }
  imageContext.putImageData(pixels,0,0);
  incidenceContext.fillStyle='#090f17';incidenceContext.fillRect(0,0,incidenceCanvas.width,incidenceCanvas.height);
  drawAxes(incidenceContext,incidenceGeometry);incidenceContext.save();incidenceContext.imageSmoothingEnabled=true;
  incidenceContext.drawImage(image,incidenceGeometry.x0,incidenceGeometry.y0,incidenceGeometry.plotWidth,incidenceGeometry.plotHeight);incidenceContext.restore();
  const selected=layerFieldIndex();
  drawContour(incidenceContext,intensities,threshold,selected===null?'#ffffff':fieldColors[selected%fieldColors.length],2.2,incidenceGeometry);
  incidenceContext.strokeStyle='#8ca0b6';incidenceContext.lineWidth=1;incidenceContext.strokeRect(incidenceGeometry.x0,incidenceGeometry.y0,incidenceGeometry.plotWidth,incidenceGeometry.plotHeight);
}

function updateProfiles(){
  const rows=values=>Array.from({length:pixelsY},(_,y)=>values.subarray(y*pixelsX,(y+1)*pixelsX));
  const axes={xValues:report.pixel_x_center_mm,yValues:report.pixel_y_center_mm,
    xBounds:report.detector.x_bounds_mm,yBounds:report.detector.y_bounds_mm,
    xLabel:'Eyebox x (mm)',yLabel:'Eyebox y (mm)'};
  const relative=intensityUnits.value==='relative';
  const means=ReportPlots.meanOverX(rows(layerValues()));
  ReportPlots.updateHeatmap({...axes,id:'eyeboxMap',
    meanValues:relative?means.map(value=>globalMaximum>0?100*value/globalMaximum:0):means,
    valueLabel:relative?'Intensity (% of global maximum)':'Local mean flux (source-power units per detector pixel)',
    note:'Includes the dim area below the intensity threshold.'});
  if(incidence.available)ReportPlots.updateHeatmap({...axes,id:'incidenceMap',
    matrix:rows(currentIncidenceValues),valueLabel:'Nominal incidence angle (deg)',
    note:'Only positions with an incoming hit have a defined incidence angle; the intensity threshold changes brightness only.'});
}

function addStat(label,value){
  const item=document.createElement('div');item.className='stat';const caption=document.createElement('span');caption.textContent=label;
  const result=document.createElement('b');result.textContent=value;item.append(caption,result);document.getElementById('stats').appendChild(item);
}

function updateTable(areaByField){
  const body=document.getElementById('angleRows');body.replaceChildren();const selected=layerFieldIndex();
  document.getElementById('peakHeading').textContent=intensityUnits.value==='relative'?'Peak intensity (% global max)':'Peak local mean flux';
  const ordered=[...report.samples].sort((a,b)=>b.fov_y_deg-a.fov_y_deg||a.fov_x_deg-b.fov_x_deg);
  ordered.forEach(sample=>{const area=areaByField[sample.field_index],row=document.createElement('tr');
    row.className=area.pixels?'qualifies':'no-area';if(selected===sample.field_index)row.classList.add('selected');
    const values=[sample.field_index,sample.source_label,compact(sample.fov_x_deg),compact(sample.fov_y_deg),
      incidence.available?compact(fieldIncidenceAngles[sample.field_index],6):'—',
      displayIntensity(sample.maximum_spatial_intensity),area.pixels,compact(area.area,6),`${compact(area.percent,5)}%`];
    values.forEach(value=>{const cell=document.createElement('td');cell.textContent=value;row.appendChild(cell);});
    const status=document.createElement('td');status.textContent=area.pixels?'Has area':'Below threshold';status.className=area.pixels?'yes':'no';row.appendChild(status);
    row.addEventListener('click',()=>{layerSelect.value=String(sample.field_index);updateReport();});body.appendChild(row);
  });
}

function updateReport(){
  const threshold=Number(thresholdInput.value),absolute=thresholdAbsolute(),selected=layerFieldIndex();
  document.getElementById('thresholdValue').value=`${threshold}% · ${exactFlux(absolute)}`;
  const areaByField=report.samples.map(sample=>areaStatistics(layerValues(sample.field_index),absolute));

  const current=areaStatistics(layerValues(selected),absolute),stats=document.getElementById('stats');stats.replaceChildren();
  const layerName=selected===null?'All angles — strongest hit per position':`x ${angleText(fieldSample(selected).fov_x_deg)}, y ${angleText(fieldSample(selected).fov_y_deg)}`;
  addStat('Layer',layerName);addStat('Display values',intensityUnits.value==='relative'?'Percent of global maximum':'Absolute local mean flux');
  addStat('Threshold',`${threshold}% = ${exactFlux(absolute)}`);addStat('Qualifying area',`${compact(current.area,6)} mm²`);
  addStat('Eyebox coverage',`${compact(current.percent,5)}%`);addStat('Qualifying pixels',`${current.pixels} of ${pixelCount}`);
  const maximum=selected===null?globalMaximum:fieldSample(selected).maximum_spatial_intensity;addStat('Layer peak',displayIntensity(maximum));
  if(incidence.available){
    const incidenceStats=incidenceStatistics(incidenceValues(selected),layerValues(selected),absolute);
    addStat('Nominal incidence to normal',incidenceStats.pixels?`${compact(incidenceStats.minimum,6)}°…${compact(incidenceStats.maximum,6)}°`:'No qualifying area');
    addStat('Flux-weighted nominal incidence',incidenceStats.mean===null?'—':`${compact(incidenceStats.mean,6)}°`);
  }
  if(current.bounds)addStat('Area bounds (x; y mm)',`${compact(current.bounds.minX)}…${compact(current.bounds.maxX)}; ${compact(current.bounds.minY)}…${compact(current.bounds.maxY)}`);
  else addStat('Area bounds (x; y mm)','No qualifying area');
  const hit=report.summary.maximum_intensity_position;addStat('Strongest spatial intensity',hit?`x ${compact(hit.pixel_x_mm)}, y ${compact(hit.pixel_y_mm)} mm · FOV (${angleText(hit.fov_x_deg)}, ${angleText(hit.fov_y_deg)})`:'—');
  document.getElementById('scaleMinimum').textContent=intensityUnits.value==='relative'?'0%':'0';
  document.getElementById('scaleMaximum').textContent=intensityUnits.value==='relative'?'100%':exactFlux(globalMaximum);
  updateTable(areaByField);drawMap();drawIncidenceMap();updateProfiles();
}

function changeThreshold(delta){
  thresholdInput.value=Math.max(Number(thresholdInput.min),Math.min(Number(thresholdInput.max),Number(thresholdInput.value)+delta));updateReport();
}
thresholdInput.addEventListener('input',updateReport);
thresholdInput.addEventListener('wheel',event=>{event.preventDefault();changeThreshold(event.deltaY<0?Number(thresholdInput.step):-Number(thresholdInput.step));},{passive:false});
document.getElementById('decreaseThreshold').addEventListener('click',()=>changeThreshold(-Number(thresholdInput.step)));
document.getElementById('increaseThreshold').addEventListener('click',()=>changeThreshold(Number(thresholdInput.step)));
layerSelect.addEventListener('change',updateReport);intensityUnits.addEventListener('change',updateReport);

function edgeIndex(edges,value){
  if(value<edges[0]||value>edges[edges.length-1])return -1;if(value===edges[edges.length-1])return edges.length-2;
  let low=0,high=edges.length-1;while(high-low>1){const middle=Math.floor((low+high)/2);if(edges[middle]<=value)low=middle;else high=middle;}return low;
}
canvas.addEventListener('mousemove',event=>{
  if(!geometry)return;const rectangle=canvas.getBoundingClientRect(),sx=(event.clientX-rectangle.left)*canvas.width/rectangle.width,sy=(event.clientY-rectangle.top)*canvas.height/rectangle.height;
  const x=geometry.minX+(sx-geometry.x0)/geometry.scale,y=geometry.maxY-(sy-geometry.y0)/geometry.scale;
  const xi=edgeIndex(report.pixel_x_edges_mm,x),yi=edgeIndex(report.pixel_y_edges_mm,y),readout=document.getElementById('hoverReadout');
  if(xi<0||yi<0){readout.textContent='Move over the map to inspect position and intensity.';return;}
  const pixelIndex=yi*pixelsX+xi,value=layerValues()[pixelIndex];let detail=`x ${compact(report.pixel_x_center_mm[xi])} mm · y ${compact(report.pixel_y_center_mm[yi])} mm · ${compact(globalMaximum>0?100*value/globalMaximum:0,6)}% · local mean flux ${exactFlux(value)}`;
  if(layerFieldIndex()===null&&strongestFieldByPixel[pixelIndex]>=0){const sample=fieldSample(strongestFieldByPixel[pixelIndex]);detail+=` · strongest FOV (${angleText(sample.fov_x_deg)}, ${angleText(sample.fov_y_deg)})`;}
  readout.textContent=detail;
});
canvas.addEventListener('mouseleave',()=>{document.getElementById('hoverReadout').textContent='Move over the map to inspect position and intensity.';});

incidenceCanvas.addEventListener('mousemove',event=>{
  if(!incidence.available||!incidenceGeometry||!currentIncidenceValues)return;
  const rectangle=incidenceCanvas.getBoundingClientRect(),sx=(event.clientX-rectangle.left)*incidenceCanvas.width/rectangle.width,sy=(event.clientY-rectangle.top)*incidenceCanvas.height/rectangle.height;
  const x=incidenceGeometry.minX+(sx-incidenceGeometry.x0)/incidenceGeometry.scale,y=incidenceGeometry.maxY-(sy-incidenceGeometry.y0)/incidenceGeometry.scale;
  const xi=edgeIndex(report.pixel_x_edges_mm,x),yi=edgeIndex(report.pixel_y_edges_mm,y),readout=document.getElementById('incidenceReadout');
  if(xi<0||yi<0){readout.textContent='Move over the map to inspect position and incidence angle.';return;}
  const pixelIndex=yi*pixelsX+xi,angle=currentIncidenceValues[pixelIndex],intensity=layerValues()[pixelIndex];
  readout.textContent=Number.isFinite(angle)
    ?`x ${compact(report.pixel_x_center_mm[xi])} mm · y ${compact(report.pixel_y_center_mm[yi])} mm · incidence ${compact(angle,7)}° · intensity ${compact(globalMaximum>0?100*intensity/globalMaximum:0,6)}%`
    :`x ${compact(report.pixel_x_center_mm[xi])} mm · y ${compact(report.pixel_y_center_mm[yi])} mm · no nominal hit`;
});
incidenceCanvas.addEventListener('mouseleave',()=>{document.getElementById('incidenceReadout').textContent='Move over the map to inspect position and incidence angle.';});

function csvValue(value){const text=String(value??'');return /[",\n]/.test(text)?`"${text.replaceAll('"','""')}"`:text;}
document.getElementById('downloadAreas').addEventListener('click',()=>{
  const threshold=Number(thresholdInput.value),absolute=thresholdAbsolute();
  const columns=['field_index','source_label','fov_x_deg','fov_y_deg','nominal_incidence_angle_deg','peak_local_mean_flux','peak_percent_of_global_max','qualifying_pixel_count','qualifying_area_mm2','eyebox_area_percent'];
  const lines=[columns.join(',')];report.samples.forEach(sample=>{const area=areaStatistics(layerValues(sample.field_index),absolute),values=[sample.field_index,sample.source_label,sample.fov_x_deg,sample.fov_y_deg,incidence.available?fieldIncidenceAngles[sample.field_index]:'',sample.maximum_spatial_intensity,sample.peak_relative_intensity_percent,area.pixels,area.area,area.percent];lines.push(values.map(csvValue).join(','));});
  const blob=new Blob([`${lines.join('\n')}\n`],{type:'text/csv'}),url=URL.createObjectURL(blob),link=document.createElement('a');
  link.href=url;link.download=`eyebox_hit_areas_at_least_${threshold}_percent.csv`;link.click();URL.revokeObjectURL(url);
});

function configurePage(){
  document.title=report.title.replace('Projector angles that hit','Hit intensity and incidence angle on');document.getElementById('title').textContent=document.title;
  document.getElementById('subtitle').textContent=`Continuous ${report.detector.x_bounds_mm[1]-report.detector.x_bounds_mm[0]} × ${report.detector.y_bounds_mm[1]-report.detector.y_bounds_mm[0]} mm eyebox · ${pixelsX} × ${pixelsY} samples per angle · ${fieldCount} independently traced projector angles`;
  report.samples.forEach(sample=>{const option=document.createElement('option');option.value=sample.field_index;option.textContent=`FOV x ${angleText(sample.fov_x_deg)}, y ${angleText(sample.fov_y_deg)} — ${sample.source_label}`;layerSelect.appendChild(option);});
  ReportPlots.addZeroButton(layerSelect,report.samples.map(sample=>({
    value:sample.field_index,coordinates:[sample.fov_x_deg,sample.fov_y_deg],
  })));
  thresholdInput.min=report.threshold.minimum_percent;thresholdInput.max=report.threshold.maximum_percent;thresholdInput.step=report.threshold.step_percent;thresholdInput.value=report.threshold.default_percent;
  if(incidence.available){
    document.getElementById('angleScaleMinimum').textContent=`${compact(incidenceMinimum,6)}°`;
    document.getElementById('angleScaleMaximum').textContent=`${compact(incidenceMaximum,6)}°`;
  }else{
    document.getElementById('incidenceContent').hidden=true;
    const unavailable=document.getElementById('incidenceUnavailable');unavailable.hidden=false;unavailable.textContent=incidence.reason;
  }
  [['sourceNpzLink','source_npz'],['sourceMetadataLink','source_metadata'],['sourceHtmlLink','source_detector_html'],['incidenceSourceLink','source_incidence_angles']].forEach(([id,key])=>{if(report.files[key]){const link=document.getElementById(id);link.href=report.files[key];link.hidden=false;}});
}
configurePage();updateReport();
</script>
</body>
</html>
"""


__all__ = ["HTML_TEMPLATE"]
