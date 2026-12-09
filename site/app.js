"use strict";
import {checkedWeights,scores,argmax} from "./cnn.js";
import {canonicalize,imageCanvas} from "./preprocess.js";
let weights;
const byId = (id) => document.getElementById(id);
const canvas = byId("drawing");
const ctx = canvas.getContext("2d", {alpha: false});
const canonical = byId("canonical");
const previewCtx = canonical.getContext("2d", {alpha: false});
const history = [];
const meters = [];
let mode = "draw", pointer = null, previous = null, file = null;
let ready = false, pending = false, generation = 0;
function resetCanvas() {
  ctx.fillStyle = "#fff";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
}
function clearResult() {
  byId("digit").textContent = "—";
  byId("score").textContent = "No prediction yet";
  byId("timing").textContent = "";

  previewCtx.fillStyle = "#000";
  previewCtx.fillRect(0, 0, 28, 28);
  for (const [meter, value] of meters) {
    meter.value = 0;
    value.textContent = "—";
  }
}
function controls() {
  byId("predict").disabled = !ready || pending || (mode === "upload" && !file);
  byId("undo").disabled = history.length === 0 || pointer !== null;
}
function changed(message) {
  generation += 1;
  clearResult();
  byId("message").textContent = message;
  controls();
}
for (let i = 0; i < 10; i += 1) {
  const row = document.createElement("div");
  row.className = "score-row";
  const digit = document.createElement("span");
  digit.textContent = String(i);
  const meter = document.createElement("meter");
  meter.min = 0; meter.max = 1; meter.value = 0;
  meter.setAttribute("aria-label", "Digit " + i + " score");
  const value = document.createElement("span");
  value.className = "score-value"; value.textContent = "—";
  row.append(digit, meter, value);
  byId("scores").append(row);
  meters.push([meter, value]);
}
function point(event) {
  const rect = canvas.getBoundingClientRect();
  return [
    (event.clientX - rect.left) * canvas.width / rect.width,
    (event.clientY - rect.top) * canvas.height / rect.height,
  ];
}
function stroke(a, b) {
  ctx.strokeStyle = "#111";
  ctx.fillStyle = "#111";
  ctx.lineWidth = 18;
  ctx.lineCap = "round"; ctx.lineJoin = "round";
  ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
  ctx.beginPath(); ctx.arc(b[0], b[1], 9, 0, Math.PI * 2); ctx.fill();
}
canvas.addEventListener("pointerdown", (event) => {
  if (pointer !== null || event.button !== 0) return;
  event.preventDefault();
  history.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
  if (history.length > 20) history.shift();
  pointer = event.pointerId;
  canvas.setPointerCapture(pointer);
  previous = point(event);
  stroke(previous, previous);
  changed("Drawing updated. Select Predict digit.");
});
canvas.addEventListener("pointermove", (event) => {
  if (event.pointerId !== pointer) return;
  const next = point(event);
  stroke(previous, next); previous = next;
});
function finish(event) {
  if (event.pointerId !== pointer) return;
  pointer = null; previous = null; controls();
}
canvas.addEventListener("pointerup", finish);
canvas.addEventListener("pointercancel", finish);
canvas.addEventListener("lostpointercapture", finish);
byId("clear").addEventListener("click", () => {
  if (pointer !== null) return;
  history.length = 0; resetCanvas(); changed("Canvas cleared.");
});
byId("undo").addEventListener("click", () => {
  if (pointer === null && history.length) {
    ctx.putImageData(history.pop(), 0, 0); changed("Last stroke removed.");
  }
});
function setMode(next) {
  mode = next;
  byId("drawing-panel").hidden = mode !== "draw";
  byId("upload-panel").hidden = mode !== "upload";
  byId("draw-mode").setAttribute("aria-pressed", String(mode === "draw"));
  byId("upload-mode").setAttribute("aria-pressed", String(mode === "upload"));
  changed(mode === "draw" ? "Draw one digit." : "Choose a PNG or JPEG image.");
}
byId("draw-mode").addEventListener("click", () => setMode("draw"));
byId("upload-mode").addEventListener("click", () => setMode("upload"));
byId("image-file").addEventListener("change", (event) => {
  file=event.target.files[0]||null;
  byId("file-name").textContent=file?file.name:"";
  changed(file?"Image selected. Predict digit.":"Choose an image.");
});
function render(result) {
  byId("digit").textContent = result.digit === null ? "?" : String(result.digit);
  byId("score").textContent = "Top model score: " + (100 * result.score).toFixed(1) + "%";
  const pixels = previewCtx.createImageData(28, 28);
  result.preview.flat().forEach((value, i) => {
    pixels.data.set([value, value, value, 255], i * 4);
  });
  previewCtx.putImageData(pixels, 0, 0);
  result.class_scores.forEach((score, i) => {
    meters[i][0].value = score;
    meters[i][1].textContent = (100 * score).toFixed(1) + "%";
  });
  byId("timing").textContent = "Preprocessing " + result.preprocessing_ms.toFixed(2)
    + " ms · inference " + result.inference_ms.toFixed(2) + " ms";

  byId("message").textContent = result.status === "uncertain"
    ? "Uncertain result. Try a clearer digit; this is an uncalibrated score rule."
    : "Prediction complete. Scores are not calibrated probabilities.";
}
byId("predict").addEventListener("click", async () => {
  if (!ready || pending || pointer !== null) return;
  const revision = generation;
  pending = true; controls();
  byId("message").textContent = "Predicting…";
  try {
    const start=performance.now();
    const source=mode==="draw"?canvas:await imageCanvas(file);
    if(revision!==generation)return;
    const input=canonicalize(source), prep=performance.now()-start;
    const modelStart=performance.now(), values=scores(input,weights), inference=performance.now()-modelStart;
    const digit=argmax(values), score=values[digit];
    const result={digit:score>=0.70?digit:null,score,class_scores:values,
      status:score>=0.70?"accepted":"uncertain",preprocessing_ms:prep,inference_ms:inference,
      preview:Array.from({length:28},(_,i)=>Array.from(input.slice(i*28,i*28+28)))};
    render(result);
  } catch (error) {
    if (revision === generation) {
      clearResult();
      byId("message").textContent = error.message || "Prediction failed.";
    }
  } finally {
    pending = false; controls();
  }
});
async function initialize() {
  resetCanvas(); clearResult(); controls();
  try {
    const response=await fetch("weights.json");
    if(!response.ok)throw Error("Model unavailable");
    weights=checkedWeights(await response.json());
    ready=true;
    byId("model-status").textContent="Ready · verified FP32 weights · browser only";
  } catch {
    byId("model-status").textContent = "Model unavailable. Reload the page or use the local release.";
  }
  controls();
}
initialize();
