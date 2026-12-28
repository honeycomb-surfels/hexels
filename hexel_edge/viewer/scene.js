"use strict";

// V1 is little-endian. Keep the interleaved payload as a view into the file.
const maxBytes = 12 + (4 << 20) + 80 * 1_000_000;
const finite = value => typeof value === "number" && Number.isFinite(Math.fround(value));
const vector = (v, n) => Array.isArray(v) && v.length === n && v.every(finite);
const dimension = n => Number.isInteger(n) && n > 0 && n <= 8192;

function loadScene(buffer) {
  const invalid = () => { throw Error("Invalid or unsupported .hexview scene."); };
  if (buffer.byteLength < 12 || buffer.byteLength > maxBytes ||
      String.fromCharCode(...new Uint8Array(buffer, 0, 8)) !== "HEXVIEW1") invalid();
  const length = new DataView(buffer).getUint32(8, true);
  if (length % 4 || length > (4 << 20) || length + 12 > buffer.byteLength) invalid();
  const header = new TextDecoder("utf-8", {fatal:true}).decode(new Uint8Array(buffer, 12, length));
  const {version, primitive_count: count, frames, background, published_v1 = false} = JSON.parse(header);
  if (version !== 1 || !Number.isInteger(count) || count < 1 || count > 1_000_000 ||
      buffer.byteLength !== 12 + length + count * 80 || !vector(background, 3) ||
      typeof published_v1 !== "boolean" || !Array.isArray(frames) ||
      !frames.length || frames.length > 2048) invalid();
  for (const {width, height, intrinsics: k, camera_to_world: m, near = 0.2} of frames) {
    if (!dimension(width) || !dimension(height) || !vector(k, 4) || k[0] <= 0 || k[1] <= 0 ||
        !vector(m, 16) || !finite(near) || near <= 0) invalid();
    for (let i = 0; i < 4; i++) if (Math.abs(m[12+i] - Number(i === 3)) > 1e-5) invalid();
    for (let i = 0; i < 3; i++) {
      for (let j = 0; j <= i; j++) {
        const dot = m[i]*m[j] + m[i+4]*m[j+4] + m[i+8]*m[j+8];
        if (Math.abs(dot - Number(i === j)) > (i === j ? 0.0041 : 0.002)) invalid();
      }
    }
    if (m[0]*(m[5]*m[10]-m[6]*m[9]) - m[1]*(m[4]*m[10]-m[6]*m[8]) +
        m[2]*(m[4]*m[9]-m[5]*m[8]) < 0.998) invalid();
  }
  const rows = new Float32Array(buffer, 12 + length);
  for (let i = 0; i < rows.length; i += 20) {
    for (let j = i; j < i + 20; j++) if (!Number.isFinite(rows[j])) invalid();
    const q = Math.hypot(rows[i+5], rows[i+6], rows[i+7], rows[i+8]);
    if (q <= 1e-8 || q > 1e19 || Math.max(Math.abs(rows[i+3]), Math.abs(rows[i+4]),
                                         Math.abs(rows[i+19])) >= 40) invalid();
  }
  return {frames, background, published_v1, rows};
}

// Start a long capture where nearby cameras see a similar part of the
// scene. Keep the original camera indices and bound work on mobile.
function openingCamera(frames) {
  if (frames.length < 5) return 0;
  const poses = frames.map(frame => frame.camera_to_world);
  const sample = poses.filter((_, i) => i % Math.ceil(poses.length / 256) === 0);
  const center = [];
  for (const i of [3,7,11]) center[i] = sample.reduce((sum, m) => sum + m[i], 0) / sample.length;
  const distance = (a,b) => Math.hypot(a[3]-b[3], a[7]-b[7], a[11]-b[11]);
  const radii = sample.map(m => distance(m, center)).sort((a,b) => a-b);
  const radius = Math.max(1e-6, radii[sample.length >> 1]);
  let best = -1, index = 0;
  poses.forEach((m, i) => {
    let support = 0;
    for (const n of sample) {
      const alignment = m[2]*n[2] + m[6]*n[6] + m[10]*n[10];
      support += Math.exp(-2*distance(m,n)/radius - 6*(1-alignment));
    }
    if (support > best) { best = support; index = i; }
  });
  return index;
}

// Back-to-front center depth for premultiplied "over". Stable reverse IDs at
// equal depths reproduce the Apple renderer's front-to-back, increasing IDs.
class DepthOrder {
  constructor(rows) {
    this.rows = rows;
    const count = rows.length / 20;
    this.ids = new Uint32Array(count);
    this.scratch = new Uint32Array(count);
    this.depth = new Float32Array(count);
    this.keys = new Uint32Array(this.depth.buffer);
    this.bins = new Uint32Array(256);
  }

  sort([x, y, z], [a, b, c]) {
    const {rows, depth, keys, bins} = this;
    let {ids, scratch} = this;
    for (let i = 0, j = 0; i < ids.length; i++, j += 20) {
      ids[i] = ids.length - 1 - i;
      depth[i] = 0 + ((rows[j]-x)*a + (rows[j+1]-y)*b + (rows[j+2]-z)*c);
      // Map signed IEEE-754 depth to an unsigned descending key.
      if ((keys[i] >>> 31) === 0) keys[i] ^= 0x7fffffff;
    }
    for (let shift = 0; shift < 32; shift += 8) {
      bins.fill(0);
      for (let i = 0; i < ids.length; i++) bins[(keys[i] >>> shift) & 255]++;
      let offset = 0;
      for (let k = 0; k < 256; k++) {
        const count = bins[k];
        bins[k] = offset;
        offset += count;
      }
      for (let i = 0; i < ids.length; i++) {
        const id = ids[i];
        scratch[bins[(keys[id] >>> shift) & 255]++] = id;
      }
      [ids, scratch] = [scratch, ids];
    }
    return ids;
  }
}

// A small procedural V1 object for checking that orbit and depth sorting work
// without packaging any captured images, external assets or network requests.
function example() {
  const n = 120, m = 40, rows = new Float32Array(n*m*20);
  for (let i = 0; i < n; i++) {
    const a = 2*Math.PI*i/n;
    for (let j = 0; j < m; j++) {
      const b = 2*Math.PI*(j + 0.5*(i%2))/m;
      const radius = 0.34 + 0.08*Math.cos(3*a + 2*b);
      const r = 0.9 + radius*Math.cos(b);
      const u = (a + Math.PI/2)/2, v = (Math.PI/2 - b)/2;
      const light = 0.62 + 0.38*(-0.7*Math.sin(a)*Math.cos(b) - 0.7*Math.sin(b));
      const t = (1 + Math.sin(a + 2*b))/2;
      rows.set([r*Math.cos(a), r*Math.sin(a), radius*Math.sin(b),
        Math.log(r*0.04), Math.log(0.043), Math.cos(u)*Math.cos(v), Math.cos(u)*Math.sin(v),
        Math.sin(u)*Math.sin(v), Math.sin(u)*Math.cos(v),
        light*(0.21 + 0.72*t), light*(0.82 + 0.32*t), light*(0.93 - 0.22*t),
        0,0,0, 0,0,0, 6,4], (i*m+j)*20);
    }
  }
  const frames = [0.55, -0.85, 1.45].map(angle => {
    const c = Math.cos(angle), s = Math.sin(angle);
    return {width: 900, height: 800, intrinsics:[1080,1080,449.5,399.5],
      camera_to_world:[1,0,0,0, 0,c,-s,4*s, 0,s,c,-4*c, 0,0,0,1]};
  });
  return {frames, background:[17/255,19/255,20/255], rows, published_v1:false};
}
