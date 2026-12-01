"""Offline presentation for per-cell minimum and maximum incidence angles."""

from __future__ import annotations

HTML_TEMPLATE = r"""<!doctype html>
<html lang="en" data-apollo14-report-layout="__REPORT_LAYOUT_VERSION__">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Cache-Control" content="no-store, no-cache, must-revalidate">
<title>Incidence-angle range by eyebox position</title>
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
.pinned-top {
  position: sticky;
  top: 0;
  z-index: 30;
  background: var(--background);
  box-shadow: 0 10px 24px rgba(0, 0, 0, .38);
}
header {
  padding: 22px max(22px, calc((100vw - 1450px) / 2));
  border-bottom: 1px solid var(--border);
  background: #172433;
}
h1 { margin: 0 0 7px; font-size: clamp(1.45rem, 3vw, 2.1rem); }
h2 { margin: 0 0 13px; font-size: 1.08rem; }
p { color: var(--muted); line-height: 1.5; }
a { color: var(--accent); }
main { max-width: 2200px; margin: 0 auto; padding: 22px; display: grid; gap: 18px; }
.card { padding: 18px; border: 1px solid var(--border); border-radius: 10px; background: var(--panel); }
.pinned-controls { max-width: 2200px; margin: 0 auto; padding: 12px 22px; }
.links { display: flex; gap: 14px; flex-wrap: wrap; margin-top: 9px; }
.controls { display: grid; grid-template-columns: minmax(190px, .45fr) minmax(560px, 2fr); gap: 18px; align-items: end; }
.unit-control { display: grid; gap: 7px; color: var(--muted); font-size: .82rem; }
.threshold-control { display: grid; gap: 7px; }
.threshold-control > label { color: var(--muted); font-size: .82rem; }
.range-row { display: grid; grid-template-columns: auto minmax(280px, 1fr) auto auto; gap: 9px; align-items: center; }
select,
button {
  min-height: 36px; border: 1px solid #46617f; border-radius: 6px;
  color: var(--text); padding: 6px 10px; font: inherit;
}
select { background: #0d1723; }
button { background: #21374d; cursor: pointer; }
button:hover { background: #2a4865; }
input[type="range"] { width: 100%; accent-color: var(--pass); }
output { min-width: 12rem; color: var(--pass); font-weight: 750; text-align: right; }
.hint { margin: 9px 0 0; font-size: .8rem; }
.angle-explanations { display: grid; grid-template-columns: repeat(4,minmax(220px,1fr)); gap: 10px; }
.angle-explanation { padding: 11px; border: 1px solid #2c4057; border-radius: 7px; background: var(--panel-alt); color: var(--muted); font-size: .82rem; line-height: 1.45; }
.angle-explanation strong { display: block; margin-bottom: 5px; color: var(--text); font-size: .9rem; }
.maps { display: grid; grid-template-columns: repeat(3, minmax(360px, 1fr)); gap: 18px; align-items: start; }
.map-shell { border: 1px solid #2d4259; border-radius: 8px; background: #090f17; overflow: hidden; }
.map-canvas { display: block; width: 100%; height: auto; cursor: crosshair; }
.readout { min-height: 2.8rem; margin: 10px 0 0; color: #d9e5f3; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: .82rem; line-height: 1.45; }
.scale { display: grid; grid-template-columns: auto 1fr auto; align-items: center; gap: 9px; color: var(--muted); font-size: .78rem; }
.scale-gradient { height: 12px; border: 1px solid #4a6078; background: linear-gradient(90deg,#34207f,#2367ae,#24a0a1,#70c570,#e2c84b,#f0783c); }
.angular-diagrams { display: grid; grid-template-columns: repeat(2, minmax(480px, 1fr)); gap: 18px; align-items: start; }
.chart-shell { border: 1px solid #2d4259; border-radius: 8px; background: #090f17; overflow: hidden; }
.chart-canvas { display: block; width: 100%; height: auto; cursor: crosshair; }
.chart-readout { min-height: 2.8rem; margin: 10px 0 0; color: #d9e5f3; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: .82rem; line-height: 1.45; }
.note { margin: 10px 0 0; font-size: .82rem; }
.stats { display: grid; grid-template-columns: repeat(5, minmax(150px, 1fr)); gap: 9px; }
.stat { padding: 10px; border: 1px solid #2c4057; border-radius: 7px; background: var(--panel-alt); color: var(--muted); font-size: .78rem; }
.stat b { display: block; margin-top: 5px; color: var(--text); font-size: .95rem; overflow-wrap: anywhere; }
@media (max-width: 1250px) {
  .controls { grid-template-columns: 1fr; }
  .maps { grid-template-columns: 1fr; }
  .angular-diagrams { grid-template-columns: 1fr; }
  .stats { grid-template-columns: repeat(3, minmax(140px, 1fr)); }
  .angle-explanations { grid-template-columns: repeat(2,minmax(220px,1fr)); }
}
@media (max-width: 680px) {
  main { padding: 12px; }
  header { padding: 13px; }
  .pinned-controls { padding: 8px 12px 12px; }
  .card { padding: 13px; }
  .range-row { grid-template-columns: auto 1fr auto; }
  output { grid-column: 1 / -1; text-align: left; }
  .stats { grid-template-columns: 1fr; }
  .angle-explanations { grid-template-columns: 1fr; }
}
</style>
</head>
<body>
<div class="pinned-top">
  <header>
    <h1 id="title">Incidence-angle range by eyebox position</h1>
    <p id="subtitle"></p>
    <nav class="links">
      <a href="report.json">report JSON</a>
      <a id="hitAngleReportLink" hidden>hit-intensity report</a>
      <a id="sourceNpzLink" hidden>source NPZ</a>
      <a id="sourceMetadataLink" hidden>source metadata</a>
      <a id="incidenceSourceLink" hidden>incidence-angle source</a>
      <a id="prescriptionSourceLink" hidden>source prescription</a>
    </nav>
  </header>
  <div class="pinned-controls">
    <section class="card threshold-card">
      <div class="controls">
        <label class="unit-control">Intensity values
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
          <datalist id="thresholdTicks">
            <option value="0"></option><option value="5"></option><option value="10"></option>
            <option value="15"></option><option value="20"></option><option value="25"></option>
            <option value="30"></option><option value="35"></option><option value="40"></option>
            <option value="45"></option><option value="50"></option><option value="55"></option>
            <option value="60"></option><option value="65"></option><option value="70"></option>
            <option value="75"></option><option value="80"></option><option value="85"></option>
            <option value="90"></option><option value="95"></option><option value="100"></option>
          </datalist>
        </div>
      </div>
      <p class="hint">Each cell uses sampled fields whose local mean intensity reaches the selected threshold. All angle color ranges are recomputed from the qualifying cells whenever the threshold changes.</p>
    </section>
  </div>
</div>
<main>

  <section class="card">
    <h2>How to read the angles</h2>
    <div class="angle-explanations">
      <div class="angle-explanation"><strong>Incidence to the normal</strong>The angle between a nominal intended-path arrival direction and the eyebox surface normal. Zero degrees is perpendicular; a larger value is more oblique.</div>
      <div class="angle-explanation"><strong>Lowest, highest, and difference</strong>For each eyebox cell, lowest and highest are taken across sampled fields that meet the selected intensity threshold there. Difference is highest minus lowest.</div>
      <div class="angle-explanation"><strong>2D angle-intensity maps</strong>The horizontal coordinate is the signed detector-local incidence x component; the vertical coordinate is the signed detector-local incidence y component. Color is qualifying local mean intensity accumulated in each 1° × 1° angular cell. On the qualifying-eyebox plot, labeled polygons bound bins reaching 10%, 25%, 50%, 75%, and 90% of the current peak angular-bin intensity.</div>
      <div class="angle-explanation"><strong>Coordinate source</strong><span id="angularNote"></span></div>
    </div>
  </section>

  <section class="maps">
    <article class="card">
      <h2>Lowest incidence angle reaching each cell</h2>
      <div class="map-shell"><canvas class="map-canvas" id="minimumMap" width="820" height="760" aria-label="Minimum nominal incidence angle at each eyebox cell"></canvas></div>
      <div id="minimumReadout" class="readout">Move over the map to inspect a cell.</div>
      <div class="scale"><span class="angleScaleMinimum"></span><div class="scale-gradient"></div><span class="angleScaleMaximum"></span></div>
    </article>
    <article class="card">
      <h2>Highest incidence angle reaching each cell</h2>
      <div class="map-shell"><canvas class="map-canvas" id="maximumMap" width="820" height="760" aria-label="Maximum nominal incidence angle at each eyebox cell"></canvas></div>
      <div id="maximumReadout" class="readout">Move over the map to inspect a cell.</div>
      <div class="scale"><span class="angleScaleMinimum"></span><div class="scale-gradient"></div><span class="angleScaleMaximum"></span></div>
    </article>
    <article class="card">
      <h2>Angle difference: highest − lowest</h2>
      <div class="map-shell"><canvas class="map-canvas" id="spanMap" width="820" height="760" aria-label="Difference between maximum and minimum nominal incidence angle at each eyebox cell"></canvas></div>
      <div id="spanReadout" class="readout">Move over the map to inspect a cell.</div>
      <div class="scale"><span class="spanScaleMinimum"></span><div class="scale-gradient"></div><span class="spanScaleMaximum"></span></div>
    </article>
  </section>

  <section class="angular-diagrams">
    <article class="card">
      <h2>2D incident-angle intensity — qualifying eyebox</h2>
      <div class="chart-shell"><canvas class="chart-canvas" id="totalAngularMap" width="820" height="760" aria-label="Qualifying eyebox intensity by incident ray angle"></canvas></div>
      <div id="totalAngularReadout" class="chart-readout">Move over the map to inspect an incident-angle bin.</div>
      <div class="scale"><span>0</span><div class="scale-gradient"></div><span id="totalAngularScaleMaximum"></span></div>
      <p class="note">Bounding polygons enclose angular bins at or above 10%, 25%, 50%, 75%, and 90% of this plot’s current maximum bin intensity.</p>
    </article>
    <article class="card">
      <h2 id="selectedAngularTitle">2D incident-angle intensity — selected eyebox cell</h2>
      <div class="chart-shell"><canvas class="chart-canvas" id="cellAngularMap" width="820" height="760" aria-label="Selected eyebox cell intensity by incident ray angle"></canvas></div>
      <div id="cellAngularReadout" class="chart-readout">Click any spatial angle map to select a cell, then move over this map.</div>
      <div class="scale"><span>0</span><div class="scale-gradient"></div><span id="cellAngularScaleMaximum"></span></div>
    </article>
  </section>

  <section class="card">
    <div id="stats" class="stats"></div>
  </section>
</main>
<script id="reportData" type="application/json">__EYEBOX_INCIDENCE_EXTREMA_DATA__</script>
<script>
const report=JSON.parse(document.getElementById('reportData').textContent);
const [fieldCount,pixelsY,pixelsX]=report.intensity.shape;
const pixelCount=pixelsY*pixelsX;
const globalMaximum=report.summary.maximum_spatial_intensity;
const fieldAngles=Float64Array.from(report.incidence_angle.values_by_field_deg);
const incidenceMinimum=report.incidence_angle.minimum_deg;
const incidenceMaximum=report.incidence_angle.maximum_deg;
const angularCoordinates=report.angular_coordinates_2d;
const fieldAngularX=Float64Array.from(angularCoordinates.horizontal_by_field_deg);
const fieldAngularY=Float64Array.from(angularCoordinates.vertical_by_field_deg);
const angularXLabel=angularCoordinates.horizontal_label;
const angularYLabel=angularCoordinates.vertical_label;
const thresholdInput=document.getElementById('threshold');
const intensityUnits=document.getElementById('intensityUnits');
let selectedThresholdPercent=report.threshold.default_percent;
const angularBinWidth=report.angular_distribution_2d.bin_width_deg;
const angularXMinimum=Math.min(...fieldAngularX)-angularBinWidth/2;
const angularYMinimum=Math.min(...fieldAngularY)-angularBinWidth/2;
const angularXBinCount=Math.max(1,Math.round((Math.max(...fieldAngularX)-Math.min(...fieldAngularX))/angularBinWidth)+1);
const angularYBinCount=Math.max(1,Math.round((Math.max(...fieldAngularY)-Math.min(...fieldAngularY))/angularBinWidth)+1);
const angularXMaximum=angularXMinimum+angularXBinCount*angularBinWidth;
const angularYMaximum=angularYMinimum+angularYBinCount*angularBinWidth;
const angularBinCount=angularXBinCount*angularYBinCount;
const angularBoundaryPercentages=Object.freeze([10,25,50,75,90]);
const angularBoundaryColors=Object.freeze(['#f5f8ff','#8de4ff','#8ff0b3','#ffe477','#ff9a73']);
const fieldAngularBins=Int32Array.from(fieldAngularX,(_,fieldIndex)=>{
  const xBin=Math.max(0,Math.min(angularXBinCount-1,Math.floor((fieldAngularX[fieldIndex]-angularXMinimum)/angularBinWidth)));
  const yBin=Math.max(0,Math.min(angularYBinCount-1,Math.floor((fieldAngularY[fieldIndex]-angularYMinimum)/angularBinWidth)));
  return yBin*angularXBinCount+xBin;
});
const initialCell=report.summary.default_selected_cell;
let selectedPixelX=initialCell?initialCell.pixel_x_index:Math.floor(pixelsX/2);
let selectedPixelY=initialCell?initialCell.pixel_y_index:Math.floor(pixelsY/2);
let selectedPixelIndex=selectedPixelY*pixelsX+selectedPixelX;

const encoded=atob(report.intensity.data_base64);
const bytes=new Uint8Array(encoded.length);
for(let index=0;index<encoded.length;index+=1)bytes[index]=encoded.charCodeAt(index);
const view=new DataView(bytes.buffer);
const intensity=new Float64Array(fieldCount*pixelCount);
for(let index=0;index<intensity.length;index+=1)intensity[index]=view.getFloat64(index*8,true);
delete report.intensity.data_base64;

const peakByPixel=new Float64Array(pixelCount);
for(let fieldIndex=0;fieldIndex<fieldCount;fieldIndex+=1){
  const offset=fieldIndex*pixelCount;
  for(let pixelIndex=0;pixelIndex<pixelCount;pixelIndex+=1){
    peakByPixel[pixelIndex]=Math.max(peakByPixel[pixelIndex],intensity[offset+pixelIndex]);
  }
}

const minimumCanvas=document.getElementById('minimumMap');
const maximumCanvas=document.getElementById('maximumMap');
const spanCanvas=document.getElementById('spanMap');
const minimumContext=minimumCanvas.getContext('2d',{alpha:false});
const maximumContext=maximumCanvas.getContext('2d',{alpha:false});
const spanContext=spanCanvas.getContext('2d',{alpha:false});
const totalAngularCanvas=document.getElementById('totalAngularMap');
const cellAngularCanvas=document.getElementById('cellAngularMap');
const totalAngularContext=totalAngularCanvas.getContext('2d',{alpha:false});
const cellAngularContext=cellAngularCanvas.getContext('2d',{alpha:false});
let minimumGeometry=null,maximumGeometry=null,spanGeometry=null,currentExtrema=null;
let currentColorMinimum=incidenceMinimum,currentColorMaximum=incidenceMaximum,currentSpanColorMaximum=incidenceMaximum-incidenceMinimum;
let currentTotalAngularDisplay=null,currentCellAngularDisplay=null;

function compact(value,digits=6){
  const number=Number(value);if(!Number.isFinite(number))return '—';if(number===0)return '0';
  return Math.abs(number)>=10000||Math.abs(number)<.001
    ?number.toExponential(Math.max(1,digits-1)).replace('e+','e')
    :Number(number.toPrecision(digits)).toString();
}
function exactFlux(value){return Number(value)===0?'0':Number(value).toExponential(9).replace('e+','e');}
function thresholdAbsolute(){return globalMaximum*selectedThresholdPercent/100;}
function displayIntensity(value){
  return intensityUnits.value==='relative'
    ?`${compact(globalMaximum>0?100*value/globalMaximum:0)}%`
    :exactFlux(value);
}

function configureThresholdControl(){
  if(intensityUnits.value==='relative'){
    thresholdInput.min=report.threshold.minimum_percent;
    thresholdInput.max=report.threshold.maximum_percent;
    thresholdInput.step=report.threshold.step_percent;
    thresholdInput.value=selectedThresholdPercent;
    thresholdInput.setAttribute('list','thresholdTicks');
    thresholdInput.setAttribute('aria-label','Minimum hit intensity relative to the global maximum');
  }else{
    const absoluteStep=globalMaximum*report.threshold.step_percent/100;
    thresholdInput.min=globalMaximum*report.threshold.minimum_percent/100;
    thresholdInput.max=globalMaximum*report.threshold.maximum_percent/100;
    thresholdInput.step=absoluteStep>0?absoluteStep:1;
    thresholdInput.value=thresholdAbsolute();
    thresholdInput.removeAttribute('list');
    thresholdInput.setAttribute('aria-label','Minimum absolute local mean hit intensity');
  }
}

function readThresholdControl(){
  const percentage=intensityUnits.value==='relative'
    ?Number(thresholdInput.value)
    :(globalMaximum>0?100*Number(thresholdInput.value)/globalMaximum:0);
  const step=report.threshold.step_percent;
  selectedThresholdPercent=Math.max(
    report.threshold.minimum_percent,
    Math.min(report.threshold.maximum_percent,Math.round(percentage/step)*step),
  );
}

function calculateExtrema(threshold){
  const minimum=new Float64Array(pixelCount);minimum.fill(Infinity);
  const maximum=new Float64Array(pixelCount);maximum.fill(-Infinity);
  const span=new Float64Array(pixelCount);
  const counts=new Uint16Array(pixelCount);
  const totalAngularIntensity=new Float64Array(angularBinCount);
  for(let fieldIndex=0;fieldIndex<fieldCount;fieldIndex+=1){
    const angle=fieldAngles[fieldIndex],angularBin=fieldAngularBins[fieldIndex],offset=fieldIndex*pixelCount;
    for(let pixelIndex=0;pixelIndex<pixelCount;pixelIndex+=1){
      const value=intensity[offset+pixelIndex];
      if(value<=0||value+1e-20<threshold)continue;
      minimum[pixelIndex]=Math.min(minimum[pixelIndex],angle);
      maximum[pixelIndex]=Math.max(maximum[pixelIndex],angle);
      counts[pixelIndex]+=1;
      totalAngularIntensity[angularBin]+=value;
    }
  }
  for(let pixelIndex=0;pixelIndex<pixelCount;pixelIndex+=1){
    if(counts[pixelIndex]===0){minimum[pixelIndex]=Number.NaN;maximum[pixelIndex]=Number.NaN;span[pixelIndex]=Number.NaN;}
    else span[pixelIndex]=maximum[pixelIndex]-minimum[pixelIndex];
  }
  return {minimum,maximum,span,counts,totalAngularIntensity};
}

function selectedCellAngularDistribution(threshold){
  const result=new Float64Array(angularBinCount);
  for(let fieldIndex=0;fieldIndex<fieldCount;fieldIndex+=1){
    const value=intensity[fieldIndex*pixelCount+selectedPixelIndex];
    if(value>0&&value+1e-20>=threshold)result[fieldAngularBins[fieldIndex]]+=value;
  }
  return result;
}

function niceTicks(minimum,maximum,target=6){
  const rough=(maximum-minimum)/target,exponent=10**Math.floor(Math.log10(rough));
  const step=[1,2,2.5,5,10].map(value=>value*exponent).reduce((best,value)=>Math.abs(value-rough)<Math.abs(best-rough)?value:best);
  const values=[];for(let value=Math.ceil(minimum/step)*step,n=0;value<=maximum+step*1e-8&&n<30;value+=step,n+=1)values.push(Math.abs(value)<1e-12?0:value);
  return values;
}

function mapGeometry(canvas){
  const width=canvas.width,height=canvas.height,left=82,right=28,top=27,bottom=82;
  const [minX,maxX]=report.detector.x_bounds_mm,[minY,maxY]=report.detector.y_bounds_mm;
  const scale=Math.min((width-left-right)/(maxX-minX),(height-top-bottom)/(maxY-minY));
  const plotWidth=(maxX-minX)*scale,plotHeight=(maxY-minY)*scale;
  const x0=left+(width-left-right-plotWidth)/2,y0=top+(height-top-bottom-plotHeight)/2;
  return {width,height,minX,maxX,minY,maxY,scale,x0,y0,plotWidth,plotHeight,
    xScreen:x=>x0+(x-minX)*scale,yScreen:y=>y0+plotHeight-(y-minY)*scale};
}

function drawAxes(context,g){
  context.save();context.font='13px Segoe UI, sans-serif';context.fillStyle='#adbdcf';context.textAlign='center';context.textBaseline='top';
  niceTicks(g.minX,g.maxX).forEach(value=>{const x=g.xScreen(value);context.strokeStyle='#526477';context.globalAlpha=.42;context.beginPath();context.moveTo(x,g.y0);context.lineTo(x,g.y0+g.plotHeight);context.stroke();context.globalAlpha=1;context.fillText(compact(value),x,g.y0+g.plotHeight+10);});
  context.textAlign='right';context.textBaseline='middle';
  niceTicks(g.minY,g.maxY).forEach(value=>{const y=g.yScreen(value);context.strokeStyle='#526477';context.globalAlpha=.42;context.beginPath();context.moveTo(g.x0,y);context.lineTo(g.x0+g.plotWidth,y);context.stroke();context.globalAlpha=1;context.fillText(compact(value),g.x0-10,y);});
  context.strokeStyle='#8ca0b6';context.lineWidth=1;context.strokeRect(g.x0,g.y0,g.plotWidth,g.plotHeight);
  context.fillStyle='#dce6f2';context.font='600 15px Segoe UI, sans-serif';context.textAlign='center';context.textBaseline='bottom';context.fillText('Eyebox x (mm)',g.x0+g.plotWidth/2,g.height-9);
  context.save();context.translate(18,g.y0+g.plotHeight/2);context.rotate(-Math.PI/2);context.fillText('Eyebox y (mm)',0,0);context.restore();context.restore();
}

function angleColor(unitValue){
  const value=Math.max(0,Math.min(1,unitValue));
  const stops=[[52,32,127],[35,103,174],[36,160,161],[112,197,112],[226,200,75],[240,120,60]];
  const scaled=value*(stops.length-1),lower=Math.min(stops.length-2,Math.floor(scaled)),amount=scaled-lower;
  return stops[lower].map((component,index)=>Math.round(component+amount*(stops[lower+1][index]-component)));
}

function drawSelectedCell(context,geometry){
  const x=geometry.xScreen(report.pixel_x_center_mm[selectedPixelX]);
  const y=geometry.yScreen(report.pixel_y_center_mm[selectedPixelY]);
  context.save();context.strokeStyle='#08111c';context.lineWidth=5;context.beginPath();context.arc(x,y,7,0,2*Math.PI);context.stroke();
  context.strokeStyle='#ffffff';context.lineWidth=2;context.beginPath();context.arc(x,y,7,0,2*Math.PI);context.stroke();
  context.beginPath();context.moveTo(x-11,y);context.lineTo(x+11,y);context.moveTo(x,y-11);context.lineTo(x,y+11);context.stroke();context.restore();
}

function drawAngleMap(canvas,context,values,colorMinimum,colorMaximum){
  const geometry=mapGeometry(canvas),image=document.createElement('canvas');image.width=pixelsX;image.height=pixelsY;
  const imageContext=image.getContext('2d'),pixels=imageContext.createImageData(pixelsX,pixelsY);
  const angleRange=Math.max(colorMaximum-colorMinimum,1e-12);
  for(let displayY=0;displayY<pixelsY;displayY+=1){
    const dataY=pixelsY-1-displayY;
    for(let x=0;x<pixelsX;x+=1){
      const value=values[dataY*pixelsX+x],offset=(displayY*pixelsX+x)*4;
      const color=Number.isFinite(value)?angleColor((value-colorMinimum)/angleRange):[9,15,23];
      pixels.data[offset]=color[0];pixels.data[offset+1]=color[1];pixels.data[offset+2]=color[2];pixels.data[offset+3]=255;
    }
  }
  imageContext.putImageData(pixels,0,0);context.fillStyle='#090f17';context.fillRect(0,0,canvas.width,canvas.height);
  context.save();context.imageSmoothingEnabled=false;context.drawImage(image,geometry.x0,geometry.y0,geometry.plotWidth,geometry.plotHeight);context.restore();
  drawAxes(context,geometry);drawSelectedCell(context,geometry);return geometry;
}

function drawAllAngleMaps(){
  minimumGeometry=drawAngleMap(minimumCanvas,minimumContext,currentExtrema.minimum,currentColorMinimum,currentColorMaximum);
  maximumGeometry=drawAngleMap(maximumCanvas,maximumContext,currentExtrema.maximum,currentColorMinimum,currentColorMaximum);
  spanGeometry=drawAngleMap(spanCanvas,spanContext,currentExtrema.span,0,currentSpanColorMaximum);
}

function angularDisplayValues(rawValues){
  const total=rawValues.reduce((sum,value)=>sum+value,0),values=new Float64Array(rawValues.length);
  if(intensityUnits.value==='relative'&&total>0){
    for(let index=0;index<values.length;index+=1)values[index]=100*rawValues[index]/total;
  }else values.set(rawValues);
  return {rawValues,values,total};
}

function angularGeometry(canvas){
  const width=canvas.width,height=canvas.height,left=88,right=28,top=27,bottom=82;
  const xRange=angularXMaximum-angularXMinimum,yRange=angularYMaximum-angularYMinimum;
  const scale=Math.min((width-left-right)/xRange,(height-top-bottom)/yRange);
  const plotWidth=xRange*scale,plotHeight=yRange*scale;
  const x0=left+(width-left-right-plotWidth)/2,y0=top+(height-top-bottom-plotHeight)/2;
  return {width,height,scale,x0,y0,plotWidth,plotHeight,
    xScreen:value=>x0+(value-angularXMinimum)*scale,
    yScreen:value=>y0+plotHeight-(value-angularYMinimum)*scale};
}

function drawAngularAxes(context,geometry){
  context.save();context.font='13px Segoe UI, sans-serif';context.fillStyle='#adbdcf';
  context.textAlign='center';context.textBaseline='top';
  niceTicks(angularXMinimum,angularXMaximum,7).forEach(value=>{const x=geometry.xScreen(value);context.strokeStyle='#526477';context.globalAlpha=.42;context.beginPath();context.moveTo(x,geometry.y0);context.lineTo(x,geometry.y0+geometry.plotHeight);context.stroke();context.globalAlpha=1;context.fillText(compact(value,4),x,geometry.y0+geometry.plotHeight+10);});
  context.textAlign='right';context.textBaseline='middle';
  niceTicks(angularYMinimum,angularYMaximum,7).forEach(value=>{const y=geometry.yScreen(value);context.strokeStyle='#526477';context.globalAlpha=.42;context.beginPath();context.moveTo(geometry.x0,y);context.lineTo(geometry.x0+geometry.plotWidth,y);context.stroke();context.globalAlpha=1;context.fillText(compact(value,4),geometry.x0-10,y);});
  context.strokeStyle='#8ca0b6';context.globalAlpha=1;context.lineWidth=1;context.strokeRect(geometry.x0,geometry.y0,geometry.plotWidth,geometry.plotHeight);
  context.fillStyle='#dce6f2';context.font='600 15px Segoe UI, sans-serif';context.textAlign='center';context.textBaseline='bottom';context.fillText(angularXLabel,geometry.x0+geometry.plotWidth/2,geometry.height-9);
  context.save();context.translate(18,geometry.y0+geometry.plotHeight/2);context.rotate(-Math.PI/2);context.fillText(angularYLabel,0,0);context.restore();context.restore();
}

function convexHull(points){
  const unique=new Map(points.map(point=>[`${point[0]},${point[1]}`,point]));
  const sorted=[...unique.values()].sort((left,right)=>left[0]-right[0]||left[1]-right[1]);
  if(sorted.length<=2)return sorted;
  const cross=(origin,a,b)=>(a[0]-origin[0])*(b[1]-origin[1])-(a[1]-origin[1])*(b[0]-origin[0]);
  const half=[];
  const append=point=>{while(half.length>=2&&cross(half[half.length-2],half[half.length-1],point)<=0)half.pop();half.push(point);};
  sorted.forEach(append);const lower=half.slice(0,-1);half.length=0;[...sorted].reverse().forEach(append);
  return lower.concat(half.slice(0,-1));
}

function angularBoundaryHull(values,maximum,percentage){
  if(!(maximum>0))return [];
  const points=[],minimum=maximum*percentage/100,tolerance=maximum*1e-12;
  for(let yBin=0;yBin<angularYBinCount;yBin+=1){
    for(let xBin=0;xBin<angularXBinCount;xBin+=1){
      if(values[yBin*angularXBinCount+xBin]+tolerance<minimum)continue;
      points.push([xBin,yBin],[xBin+1,yBin],[xBin+1,yBin+1],[xBin,yBin+1]);
    }
  }
  return convexHull(points);
}

function drawAngularBoundingPolygons(context,geometry,values,maximum){
  if(!(maximum>0))return;
  const labels=[];
  angularBoundaryPercentages.forEach((percentage,index)=>{
    const hull=angularBoundaryHull(values,maximum,percentage);
    if(hull.length<3)return;
    const screen=hull.map(([x,y])=>[
      geometry.xScreen(angularXMinimum+x*angularBinWidth),
      geometry.yScreen(angularYMinimum+y*angularBinWidth),
    ]);
    const color=angularBoundaryColors[index];
    context.save();context.lineJoin='round';context.lineCap='round';context.setLineDash([7,5]);context.beginPath();
    screen.forEach(([x,y],pointIndex)=>{if(pointIndex===0)context.moveTo(x,y);else context.lineTo(x,y);});context.closePath();
    context.strokeStyle='rgba(3,8,14,.55)';context.lineWidth=3;context.stroke();
    context.strokeStyle=color;context.globalAlpha=.72;context.lineWidth=1.4;context.stroke();context.restore();
    const anchor=screen.reduce((best,point)=>point[0]>best[0]||(point[0]===best[0]&&point[1]<best[1])?point:best);
    labels.push({percentage,color,anchor});
  });

  const occupied=[];
  labels.forEach(({percentage,color,anchor})=>{
    const text=`${percentage}%`;
    context.save();context.font='700 14px Segoe UI, sans-serif';context.textAlign='left';context.textBaseline='middle';
    const width=context.measureText(text).width+12,height=22;
    let x=anchor[0]+8;if(x+width>geometry.x0+geometry.plotWidth-3)x=anchor[0]-width-8;
    x=Math.max(geometry.x0+3,Math.min(x,geometry.x0+geometry.plotWidth-width-3));
    let y=Math.max(geometry.y0+3,Math.min(anchor[1]-height/2,geometry.y0+geometry.plotHeight-height-3));
    for(let attempt=0;attempt<12&&occupied.some(box=>x<box.x+box.width+3&&x+width+3>box.x&&y<box.y+box.height+3&&y+height+3>box.y);attempt+=1){
      y+=height+4;if(y+height>geometry.y0+geometry.plotHeight-3)y=geometry.y0+3+attempt*3;
    }
    occupied.push({x,y,width,height});
    context.strokeStyle='rgba(220,230,242,.45)';context.lineWidth=1;context.setLineDash([3,4]);context.beginPath();context.moveTo(anchor[0],anchor[1]);context.lineTo(x>anchor[0]?x:x+width,y+height/2);context.stroke();context.setLineDash([]);
    context.fillStyle='rgba(9,15,23,.94)';context.fillRect(x,y,width,height);context.strokeStyle=color;context.lineWidth=1.5;context.strokeRect(x,y,width,height);
    context.fillStyle=color;context.fillText(text,x+6,y+height/2);context.restore();
  });
}

function drawAngularHeatmap(canvas,context,rawValues,showBoundingPolygons=false){
  const display=angularDisplayValues(rawValues),geometry=angularGeometry(canvas);
  const maximum=Math.max(0,...display.values);
  context.fillStyle='#090f17';context.fillRect(0,0,canvas.width,canvas.height);
  for(let yBin=0;yBin<angularYBinCount;yBin+=1){
    const y0=geometry.yScreen(angularYMinimum+(yBin+1)*angularBinWidth);
    const y1=geometry.yScreen(angularYMinimum+yBin*angularBinWidth);
    for(let xBin=0;xBin<angularXBinCount;xBin+=1){
      const index=yBin*angularXBinCount+xBin,value=display.values[index];
      if(!(value>0))continue;
      const color=angleColor(maximum>0?value/maximum:0);
      const x0=geometry.xScreen(angularXMinimum+xBin*angularBinWidth);
      const x1=geometry.xScreen(angularXMinimum+(xBin+1)*angularBinWidth);
      context.fillStyle=`rgb(${color[0]},${color[1]},${color[2]})`;
      context.fillRect(x0,y0,Math.max(1,x1-x0),Math.max(1,y1-y0));
    }
  }
  drawAngularAxes(context,geometry);
  if(showBoundingPolygons)drawAngularBoundingPolygons(context,geometry,display.values,maximum);
  return {...display,...geometry,maximum};
}

function angularSummary(display,scope){
  const populated=display.rawValues.reduce((count,value)=>count+(value>0),0);
  const normalization=intensityUnits.value==='relative'?' · distribution normalized to 100%':'';
  return `${scope} · ${angularBinWidth}° × ${angularBinWidth}° bins · ${populated} populated bins${normalization} · qualifying intensity sum ${exactFlux(display.total)}`;
}

function angularScaleMaximum(display){
  return intensityUnits.value==='relative'?`${compact(display.maximum)}%`:exactFlux(display.maximum);
}

function updateAngularCharts(){
  const threshold=thresholdAbsolute(),cellValues=selectedCellAngularDistribution(threshold);
  currentTotalAngularDisplay=drawAngularHeatmap(totalAngularCanvas,totalAngularContext,currentExtrema.totalAngularIntensity,true);
  currentCellAngularDisplay=drawAngularHeatmap(cellAngularCanvas,cellAngularContext,cellValues);
  currentTotalAngularDisplay.summary=angularSummary(currentTotalAngularDisplay,'All qualifying cells');
  const coordinates=`Selected cell x ${compact(report.pixel_x_center_mm[selectedPixelX])} mm, y ${compact(report.pixel_y_center_mm[selectedPixelY])} mm`;
  currentCellAngularDisplay.summary=angularSummary(currentCellAngularDisplay,coordinates);
  document.getElementById('selectedAngularTitle').textContent=`2D incident-angle intensity — selected cell (x ${compact(report.pixel_x_center_mm[selectedPixelX])} mm, y ${compact(report.pixel_y_center_mm[selectedPixelY])} mm)`;
  document.getElementById('totalAngularReadout').textContent=currentTotalAngularDisplay.summary;
  document.getElementById('cellAngularReadout').textContent=currentCellAngularDisplay.summary;
  document.getElementById('totalAngularScaleMaximum').textContent=angularScaleMaximum(currentTotalAngularDisplay);
  document.getElementById('cellAngularScaleMaximum').textContent=angularScaleMaximum(currentCellAngularDisplay);
}

function addStat(label,value){
  const item=document.createElement('div');item.className='stat';const caption=document.createElement('span');caption.textContent=label;
  const result=document.createElement('b');result.textContent=value;item.append(caption,result);document.getElementById('stats').appendChild(item);
}

function populatedArea(counts){
  let area=0,cells=0;
  for(let y=0;y<pixelsY;y+=1){
    const height=report.pixel_y_edges_mm[y+1]-report.pixel_y_edges_mm[y];
    for(let x=0;x<pixelsX;x+=1){
      if(counts[y*pixelsX+x]===0)continue;
      area+=(report.pixel_x_edges_mm[x+1]-report.pixel_x_edges_mm[x])*height;cells+=1;
    }
  }
  return {area,cells};
}

function updateReport(){
  const threshold=thresholdAbsolute();currentExtrema=calculateExtrema(threshold);
  const coverage=populatedArea(currentExtrema.counts),detectorArea=(report.detector.x_bounds_mm[1]-report.detector.x_bounds_mm[0])*(report.detector.y_bounds_mm[1]-report.detector.y_bounds_mm[0]);
  let lowest=Infinity,highest=-Infinity,largestSpan=0,maximumCount=0;
  for(let pixelIndex=0;pixelIndex<pixelCount;pixelIndex+=1){
    if(currentExtrema.counts[pixelIndex]===0)continue;
    lowest=Math.min(lowest,currentExtrema.minimum[pixelIndex]);highest=Math.max(highest,currentExtrema.maximum[pixelIndex]);
    largestSpan=Math.max(largestSpan,currentExtrema.maximum[pixelIndex]-currentExtrema.minimum[pixelIndex]);maximumCount=Math.max(maximumCount,currentExtrema.counts[pixelIndex]);
  }
  currentColorMinimum=coverage.cells?lowest:incidenceMinimum;currentColorMaximum=coverage.cells?highest:incidenceMaximum;
  currentSpanColorMaximum=coverage.cells?largestSpan:incidenceMaximum-incidenceMinimum;
  drawAllAngleMaps();
  document.querySelectorAll('.angleScaleMinimum').forEach(element=>{element.textContent=`${compact(currentColorMinimum,4)}°`;});
  document.querySelectorAll('.angleScaleMaximum').forEach(element=>{element.textContent=`${compact(currentColorMaximum,4)}°`;});
  document.querySelectorAll('.spanScaleMinimum').forEach(element=>{element.textContent='0°';});
  document.querySelectorAll('.spanScaleMaximum').forEach(element=>{element.textContent=`${compact(currentSpanColorMaximum,4)}°`;});
  document.getElementById('thresholdValue').value=displayIntensity(threshold);
  const stats=document.getElementById('stats');stats.replaceChildren();
  addStat('Threshold',displayIntensity(threshold));
  addStat('Cells reached',`${coverage.cells} of ${pixelCount}`);
  addStat('Eyebox area reached',`${compact(coverage.area)} mm² (${compact(detectorArea>0?100*coverage.area/detectorArea:0)}%)`);
  addStat('Angle range present',coverage.cells?`${compact(lowest)}°…${compact(highest)}°`:'No qualifying cells');
  addStat('Largest per-cell span',coverage.cells?`${compact(largestSpan)}°`:'—');
  addStat('Most fields in one cell',String(maximumCount));
  updateAngularCharts();
}

function changeThreshold(stepCount){
  selectedThresholdPercent=Math.max(
    report.threshold.minimum_percent,
    Math.min(
      report.threshold.maximum_percent,
      selectedThresholdPercent+stepCount*report.threshold.step_percent,
    ),
  );
  configureThresholdControl();updateReport();
}
thresholdInput.addEventListener('input',()=>{readThresholdControl();updateReport();});
thresholdInput.addEventListener('wheel',event=>{event.preventDefault();changeThreshold(event.deltaY<0?1:-1);},{passive:false});
document.getElementById('decreaseThreshold').addEventListener('click',()=>changeThreshold(-1));
document.getElementById('increaseThreshold').addEventListener('click',()=>changeThreshold(1));
intensityUnits.addEventListener('change',()=>{configureThresholdControl();updateReport();});

function edgeIndex(edges,value){
  if(value<edges[0]||value>edges[edges.length-1])return -1;if(value===edges[edges.length-1])return edges.length-2;
  let low=0,high=edges.length-1;while(high-low>1){const middle=Math.floor((low+high)/2);if(edges[middle]<=value)low=middle;else high=middle;}return low;
}

function mapCellFromEvent(canvas,geometry,event){
  if(!geometry)return null;
  const rectangle=canvas.getBoundingClientRect(),sx=(event.clientX-rectangle.left)*canvas.width/rectangle.width,sy=(event.clientY-rectangle.top)*canvas.height/rectangle.height;
  const x=geometry.minX+(sx-geometry.x0)/geometry.scale,y=geometry.maxY-(sy-geometry.y0)/geometry.scale;
  const xi=edgeIndex(report.pixel_x_edges_mm,x),yi=edgeIndex(report.pixel_y_edges_mm,y);
  return xi<0||yi<0?null:{xi,yi,pixelIndex:yi*pixelsX+xi};
}

function attachHover(canvas,readoutId,geometryGetter){
  const readout=document.getElementById(readoutId);
  canvas.addEventListener('mousemove',event=>{
    const geometry=geometryGetter();if(!geometry||!currentExtrema)return;
    const cell=mapCellFromEvent(canvas,geometry,event);
    if(!cell){readout.textContent='Move over the map to inspect a cell.';return;}
    const {xi,yi,pixelIndex}=cell,count=currentExtrema.counts[pixelIndex];
    if(count===0){readout.textContent=`x ${compact(report.pixel_x_center_mm[xi])} mm · y ${compact(report.pixel_y_center_mm[yi])} mm · no sampled field reaches the selected intensity`;return;}
    const minimum=currentExtrema.minimum[pixelIndex],maximum=currentExtrema.maximum[pixelIndex];
    readout.textContent=`x ${compact(report.pixel_x_center_mm[xi])} mm · y ${compact(report.pixel_y_center_mm[yi])} mm · lowest ${compact(minimum)}° · highest ${compact(maximum)}° · span ${compact(maximum-minimum)}° · ${count} fields · cell peak ${displayIntensity(peakByPixel[pixelIndex])} · click for angular distribution`;
  });
  canvas.addEventListener('mouseleave',()=>{readout.textContent='Move over the map to inspect a cell.';});
  canvas.addEventListener('click',event=>{
    const cell=mapCellFromEvent(canvas,geometryGetter(),event);if(!cell||!currentExtrema)return;
    selectedPixelX=cell.xi;selectedPixelY=cell.yi;selectedPixelIndex=cell.pixelIndex;
    drawAllAngleMaps();updateAngularCharts();
  });
}
attachHover(minimumCanvas,'minimumReadout',()=>minimumGeometry);
attachHover(maximumCanvas,'maximumReadout',()=>maximumGeometry);
attachHover(spanCanvas,'spanReadout',()=>spanGeometry);

function attachAngularHover(canvas,readoutId,displayGetter){
  const readout=document.getElementById(readoutId);
  canvas.addEventListener('mousemove',event=>{
    const display=displayGetter();if(!display)return;
    const rectangle=canvas.getBoundingClientRect();
    const screenX=(event.clientX-rectangle.left)*canvas.width/rectangle.width;
    const screenY=(event.clientY-rectangle.top)*canvas.height/rectangle.height;
    const localX=angularXMinimum+(screenX-display.x0)/display.scale;
    const localY=angularYMaximum-(screenY-display.y0)/display.scale;
    const xBin=Math.floor((localX-angularXMinimum)/angularBinWidth);
    const yBin=Math.floor((localY-angularYMinimum)/angularBinWidth);
    if(xBin<0||xBin>=angularXBinCount||yBin<0||yBin>=angularYBinCount){readout.textContent=display.summary;return;}
    const bin=yBin*angularXBinCount+xBin,raw=display.rawValues[bin];
    const xLower=angularXMinimum+xBin*angularBinWidth,xUpper=xLower+angularBinWidth;
    const yLower=angularYMinimum+yBin*angularBinWidth,yUpper=yLower+angularBinWidth;
    const value=intensityUnits.value==='relative'?`${compact(display.values[bin])}%`:exactFlux(raw);
    const share=display.total>0?100*raw/display.total:0;
    readout.textContent=`incidence x ${compact(xLower,4)}° to ${compact(xUpper,4)}° · incidence y ${compact(yLower,4)}° to ${compact(yUpper,4)}° · ${value} · ${compact(share)}% of qualifying intensity`;
  });
  canvas.addEventListener('mouseleave',()=>{const display=displayGetter();if(display)readout.textContent=display.summary;});
}
attachAngularHover(totalAngularCanvas,'totalAngularReadout',()=>currentTotalAngularDisplay);
attachAngularHover(cellAngularCanvas,'cellAngularReadout',()=>currentCellAngularDisplay);

function configurePage(){
  document.title=report.title;document.getElementById('title').textContent=report.title;
  document.getElementById('subtitle').textContent=`${report.detector.x_bounds_mm[1]-report.detector.x_bounds_mm[0]} × ${report.detector.y_bounds_mm[1]-report.detector.y_bounds_mm[0]} mm eyebox · ${pixelsX} × ${pixelsY} cells · ${fieldCount} independently traced nominal directions`;
  configureThresholdControl();
  document.getElementById('angularNote').textContent='Both angular coordinates describe the nominal ray at the eyebox plane: incidence x is horizontal and incidence y is vertical. They are independent of the projector coordinate names. No Zemax retrace or angle interpolation is used.';
  [['hitAngleReportLink','source_hit_angle_report'],['sourceNpzLink','source_npz'],['sourceMetadataLink','source_metadata'],['incidenceSourceLink','source_incidence_angles'],['prescriptionSourceLink','source_prescription']].forEach(([id,key])=>{if(report.files[key]){const link=document.getElementById(id);link.href=report.files[key];link.hidden=false;}});
}
configurePage();updateReport();
</script>
</body>
</html>
"""


__all__ = ["HTML_TEMPLATE"]
