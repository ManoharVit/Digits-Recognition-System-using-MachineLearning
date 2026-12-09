"use strict";
// Fixed architecture reference, NHWC activations and OHWI LiteRT filters.
const shapes = {w1:288,b1:32,w2:18432,b2:64,w3:16000,b3:10};
export function checkedWeights(raw) {
  if (raw.source_sha256 !== "c1d7788ff1c41567b95ee5f4b94869bdb08e6f02993317189dacceb73716cffa")
    throw Error("Unexpected model source");
  const weights = {};
  for (const [name, size] of Object.entries(shapes)) {
    if (!Array.isArray(raw[name]) || raw[name].length !== size ||
        !raw[name].every(Number.isFinite)) throw Error("Invalid model tensor");
    weights[name] = new Float32Array(raw[name]);
  }
  return weights;
}
function conv(input, side, channels, outputChannels, weights, bias) {
  const size = side - 2;
  const output = new Float32Array(size * size * outputChannels);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    for (let k = 0; k < outputChannels; k++) {
      let sum = bias[k];
      for (let dy = 0; dy < 3; dy++) for (let dx = 0; dx < 3; dx++) {
        const a = ((y + dy) * side + x + dx) * channels;
        const b = ((k * 3 + dy) * 3 + dx) * channels;
        for (let c = 0; c < channels; c++) sum += input[a + c] * weights[b + c];
      }
      output[(y * size + x) * outputChannels + k] = Math.max(0, sum);
    }
  }
  return output;
}
function pool(input, side, channels) {
  const size = Math.floor(side / 2);
  const output = new Float32Array(size * size * channels);
  for (let y = 0; y < size; y++) for (let x = 0; x < size; x++) {
    const i = (2 * y * side + 2 * x) * channels;
    for (let k = 0; k < channels; k++)
      output[(y * size + x) * channels + k] = Math.max(
        input[i+k], input[i+channels+k],
        input[i+side*channels+k], input[i+(side+1)*channels+k]);
  }
  return output;
}
export function scores(pixels, w) {
  if (pixels.length !== 784 || !Array.from(pixels).every(v => Number.isInteger(v) && v >= 0 && v <= 255))
    throw Error("Expected 784 canonical pixels");
  const input = Float32Array.from(pixels, x => x / 255);
  const a = pool(conv(input,28,1,32,w.w1,w.b1),26,32);
  const b = pool(conv(a,13,32,64,w.w2,w.b2),11,64);
  const logits = Array.from(w.b3);
  for (let k = 0; k < 10; k++) for (let i = 0; i < 1600; i++)
    logits[k] += b[i] * w.w3[k*1600+i];
  const max = Math.max(...logits);
  const exp = logits.map(v => Math.exp(v-max));
  const total = exp.reduce((a,b)=>a+b,0);
  return exp.map(v=>v/total);
}
export function argmax(values) {
  return values.reduce((best,v,i)=>v>values[best]?i:best,0);
}
