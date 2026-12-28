"use strict";

const $ = id => document.getElementById(id);
const canvas = document.querySelector("canvas");
const viewport = canvas.parentElement;
const pointers = new Map();
let renderer, scene, camera, base, distance, yaw, pitch, zoom;
let pending = false, dirty = true, fileRequest = 0;
let offsetX = 0, offsetY = 0, tap;
let photos;

function decodeBase64(encoded) {
  return Uint8Array.fromBase64 ? Uint8Array.fromBase64(encoded) :
    Uint8Array.from(atob(encoded), char => char.charCodeAt(0));
}

function embeddedPhotos(template, frames) {
  const text = template.content.textContent;
  template.remove();
  if (text.length > 32 << 20) throw Error("Too many textures.");
  const entries = JSON.parse(text), seen = new Set();
  if (!Array.isArray(entries) || entries.length < 4 || entries.length > 24) throw Error("Invalid photo count.");
  return entries.map(({index,data}) => {
    if (!Number.isInteger(index) || !frames[index] || seen.has(index) ||
        typeof data !== "string" || data.length > 2 << 20 || !data.startsWith("/9j/")) {
      throw Error("Invalid texture.");
    }
    seen.add(index);
    const {camera_to_world:m, intrinsics:[fx,fy,cx,cy], width, height, near = 0.2} = frames[index];
    return {data, origin:[m[3],m[7],m[11],near], axes:[m[0],m[4],m[8],m[1],m[5],m[9],m[2],m[6],m[10]],
      k:[fx/width,fy/height,(cx+0.5)/width,(cy+0.5)/height]};
  });
}

function enablePhotos(sources) {
  photos = new PhotoLayer(renderer, sources);
  photos.onReady = () => draw();
  photos.onFailure = () => {
    photos = null;
    $("appearance").hidden = true;
    showError(Error("Photo texture unavailable. Showing hexel colors."));
    draw();
  };
  $("appearance").hidden = false;
  $("appearance").onclick = () => {
    if (photos.enabled) photos.release();
    else photos.enabled = true;
    $("appearance").setAttribute("aria-pressed", String(photos.enabled));
    $("appearance").textContent = photos.enabled ? "Photo texture" : "Hexels";
    draw();
  };
}

function showError(error) {
  $("error").hidden = false;
  $("error").querySelector("span").textContent = error.message;
}

function draw(sort = false) {
  dirty ||= sort;
  if (pending) return;
  pending = true;
  requestAnimationFrame(() => {
    pending = false;
    const {width, height, intrinsics:[fx,fy,px,py]} = camera;
    const cx = px + offsetX, cy = py + offsetY;
    const fit = Math.min(viewport.clientWidth / width, viewport.clientHeight / height);
    canvas.style.width = width * fit + "px";
    canvas.style.height = height * fit + "px";
    // Limit fragment cost during interaction and restore quality on release.
    const scale = Math.min(fit * devicePixelRatio, (pointers.size ? 960 : 2560) / Math.max(width,height));
    const x = Math.max(1, Math.round(width * scale)), y = Math.max(1, Math.round(height * scale));
    // Apple uses integer pixel centers and a right/down/forward CV camera.
    camera.projection = [2*zoom*fx/width, -2*zoom*fy/height, (2*cx+1)/width-1, 1-(2*cy+1)/height];
    camera.calibration = [zoom*fx, zoom*fy, cx, cy];
    if (photos) photos.bind(camera);
    renderer.render(camera, x, y, dirty);
    dirty = false;
  });
}

function selectCamera(index) {
  const count = scene.frames.length;
  index = Math.max(0, Math.min(count-1, index));
  $("view").max = count;
  $("view").value = index+1;
  $("number").textContent = (index+1) + " / " + count;
  $("prev").disabled = index === 0;
  $("next").disabled = index === count-1;
  $("view").disabled = count === 1;
  const frame = scene.frames[index], m = frame.camera_to_world;
  const column = i => [m[i], m[i+4], m[i+8]];
  camera = {...frame, right:column(0), down:column(1), forward:column(2), origin:column(3), near:frame.near ?? 0.2};
  base = {...camera};
  yaw = pitch = 0;
  zoom = 1;
  // A robust orbit pivot from a bounded sample of visible center depths.
  const depths = [], {rows} = scene;
  const step = 20 * Math.ceil(rows.length / (20*2048));
  for (let i = 0; i < rows.length; i += step) {
    const depth = (rows[i]-m[3])*m[2] + (rows[i+1]-m[7])*m[6] + (rows[i+2]-m[11])*m[10];
    if (depth > camera.near) depths.push(depth);
  }
  depths.sort((a,b) => a-b);
  distance = depths[depths.length >> 1] ?? camera.near * 5;
  offsetX = offsetY = 0;
  draw(true);
  updateScale();
}

function orbit(dx, dy) {
  yaw -= dx * 4 / canvas.clientWidth;
  pitch = Math.max(-1.55, Math.min(1.55, pitch - dy * 4 / canvas.clientHeight));
  const rotate = (a,b,t) => a.map((v,i) => v*Math.cos(t) + b[i]*Math.sin(t));
  const heading = rotate(base.forward, base.right, yaw);
  camera.right = rotate(base.right, base.forward, -yaw);
  camera.forward = rotate(heading, base.down, pitch);
  camera.down = rotate(base.down, heading, -pitch);
  camera.origin = base.origin.map((v,i) => v + distance*(base.forward[i]-camera.forward[i]));
  draw(true);
}

function updateScale() {
  $("scale").textContent = Number(zoom.toFixed(2)) + "×";
  $("minus").disabled = zoom <= 0.25;
  $("plus").disabled = zoom >= 12;
  $("hint").textContent = (zoom > 1 ? "Drag to pan" : "Drag to orbit") +
    " · Pinch or scroll to zoom · Tap to hide controls";
}

function pan(dx, dy) {
  const {width, height} = camera;
  const clamp = (value, size) => Math.max(-1, Math.min(1, value)) * size;
  const limit = Math.max(0, zoom - 1) / 2;
  offsetX = limit ? clamp((offsetX/width + dx/canvas.clientWidth)/limit, width*limit) : 0;
  offsetY = limit ? clamp((offsetY/height + dy/canvas.clientHeight)/limit, height*limit) : 0;
  draw();
}

// Keep the point under a pinch or scroll fixed as the focal length changes.
function magnify(factor, point, dx = 0, dy = 0) {
  const old = zoom, rect = canvas.getBoundingClientRect();
  zoom = Math.min(12, Math.max(0.25, zoom * factor));
  const [, , cx, cy] = camera.intrinsics;
  const x = point ? point.clientX - rect.left : rect.width/2;
  const y = point ? point.clientY - rect.top : rect.height/2;
  offsetX += (1 - zoom/old)*((x-dx)*camera.width/rect.width - cx - 0.5 - offsetX);
  offsetY += (1 - zoom/old)*((y-dy)*camera.height/rect.height - cy - 0.5 - offsetY);
  pan(dx, dy);
  updateScale();
}

function toggleControls() {
  const hidden = document.body.classList.toggle("focus");
  const label = hidden ? "Show controls" : "Hide controls";
  $("focus").setAttribute("aria-label", label);
  $("focus").title = label;
  draw();
}

function display(model, name) {
  renderer.setScene(model);
  if (photos) {
    photos.release();
    photos = null;
    $("appearance").hidden = true;
    $("appearance").onclick = null;
  }
  scene = model;
  $("error").hidden = true;
  $("info").textContent = name;
  if (name !== "Torus sample") {
    $("caption").textContent = (scene.rows.length/20).toLocaleString() + " hexels · Local 3D view";
  }
  selectCamera(openingCamera(scene.frames));
}

async function openFile(file) {
  if (!file) return;
  const request = ++fileRequest;
  try {
    if (file.size > maxBytes) throw Error("The scene exceeds the 1 million hexel limit.");
    const buffer = await file.arrayBuffer();
    if (request === fileRequest) display(loadScene(buffer), file.name);
  } catch (error) {
    if (request === fileRequest) showError(error);
  }
}

function start() {
  const memory = $("memory");
  if (memory) {
    const encoded = memory.content.textContent.trim();
    memory.remove();
    const model = loadScene(decodeBase64(encoded).buffer);
    const template = $("textures");
    let sources;
    if (template) {
      try {
        sources = embeddedPhotos(template, model.frames);
        renderer = new Renderer(canvas, true);
      } catch { sources = null; }
    }
    if (!renderer) renderer = new Renderer(canvas);
    display(model, "3D memory");
    if (sources) enablePhotos(sources);
    else if (template) showError(Error("Photo texture unavailable. Showing hexel colors."));
  } else {
    renderer = new Renderer(canvas);
    display(example(), "Torus sample");
  }
  $("focus").onclick = toggleControls;
  $("close").onclick = () => { $("error").hidden = true; };
  $("plus").onclick = () => magnify(1.5);
  $("minus").onclick = () => magnify(1/1.5);
  $("open").onclick = () => $("file").click();
  $("file").onchange = event => {
    openFile(event.target.files[0]);
    event.target.value = "";
  };
  document.ondragover = event => event.preventDefault();
  document.ondrop = event => { event.preventDefault(); openFile(event.dataTransfer.files[0]); };
  $("view").oninput = event => selectCamera(event.target.valueAsNumber - 1);
  $("prev").onclick = () => selectCamera($("view").valueAsNumber - 2);
  $("next").onclick = () => selectCamera($("view").valueAsNumber);
  $("reset").onclick = () => selectCamera($("view").valueAsNumber - 1);
  document.onkeydown = event => {
    if (event.key === "Escape" && document.body.classList.contains("focus")) toggleControls();
  };
  canvas.onkeydown = event => {
    const directions = {ArrowRight:[18,0], ArrowLeft:[-18,0], ArrowDown:[0,18], ArrowUp:[0,-18]};
    if (directions[event.key]) (zoom > 1 ? pan : orbit)(...directions[event.key]);
    else if (event.key === "+" || event.key === "=") magnify(1.5);
    else if (event.key === "-") magnify(1/1.5);
    else if (event.key === "Home") $("reset").click();
    else return;
    event.preventDefault();
  };
  canvas.onwheel = event => { event.preventDefault(); magnify(Math.exp(-event.deltaY*0.0015), event); };
  canvas.onpointerdown = event => {
    canvas.setPointerCapture(event.pointerId);
    pointers.set(event.pointerId, event);
    tap = pointers.size === 1 ? event : null;
  };
  canvas.onpointermove = event => {
    const last = pointers.get(event.pointerId);
    if (!last) return;
    pointers.set(event.pointerId, event);
    if (tap && Math.hypot(event.clientX-tap.clientX, event.clientY-tap.clientY) > 5) tap = null;
    if (pointers.size === 1 && !tap) (zoom > 1 ? pan : orbit)(event.clientX-last.clientX, event.clientY-last.clientY);
    if (pointers.size === 2) {
      const other = [...pointers.values()].find(p => p !== event);
      const span = p => Math.max(1, Math.hypot(p.clientX-other.clientX, p.clientY-other.clientY));
      const center = {clientX:(event.clientX+other.clientX)/2, clientY:(event.clientY+other.clientY)/2};
      magnify(span(event)/span(last), center, (event.clientX-last.clientX)/2, (event.clientY-last.clientY)/2);
    }
  };
  canvas.onpointerup = event => {
    if (tap && tap.pointerId === event.pointerId && event.button === 0) toggleControls();
    tap = null;
  };
  canvas.onlostpointercapture = event => { pointers.delete(event.pointerId); tap = null; draw(); };
  canvas.onwebglcontextlost = event => {
    event.preventDefault();
    if (photos) photos.release();
    showError(Error("GPU context lost."));
  };
  canvas.onwebglcontextrestored = () => {
    renderer = new Renderer(canvas, !!photos);
    renderer.setScene(scene);
    if (photos) {
      enablePhotos(photos.sources);
      photos.enabled = $("appearance").getAttribute("aria-pressed") === "true";
    }
    $("error").hidden = true;
    draw(true);
  };
  window.onresize = () => draw();
}

try { start(); } catch (error) { showError(error); $("open").disabled = true; }
