"use strict";

// Rasterize each cutoff hexagon in 3D. Perspective-correct interpolation of
// uv gives the same local coordinates as intersecting the camera ray with
// the primitive's plane, including for tilted and near-clipped primitives.
const vertexSource = `#version 300 es
precision highp float;
precision highp int;
layout(location=0) in vec2 corner;
layout(location=1) in uint id;
uniform highp sampler2D parameters;
uniform mat3 axes;
uniform vec3 origin;
uniform vec4 projection;
uniform vec4 intrinsics;
uniform float near;
uniform bool published;
out vec2 uv;
flat out vec3 rgb, gradU, gradV;
flat out float opacity, softness;
flat out vec4 bounds;
#ifdef PHOTOS
out vec3 world;
#endif

vec4 readRow(int column) {
  int i = int(id)*5 + column;
  return texelFetch(parameters, ivec2(i % 2048, i / 2048), 0);
}
// Published checkpoints also clip support to historical 16px tile ranges.
// Reproduce PublishedV1Visibility.swift in the stored camera's pixel grid.
vec4 publishedBounds(vec3 p, vec3 u, vec3 v) {
  vec3 z = vec3(u.z, v.z, p.z);
  vec3 x = intrinsics.x * vec3(u.x,v.x,p.x) + intrinsics.z * z;
  vec3 y = intrinsics.y * vec3(u.y,v.y,p.y) + intrinsics.w * z;
  float r = 1.15470054 * (1.0 + 5.537334267/softness);
  vec3 circle = vec3(r*r, r*r, -1);
  float det = dot(circle, z*z);
  if (det == 0.0) return vec4(0);
  vec3 weights = circle / det;
  vec2 mid = vec2(dot(weights, x*z), dot(weights, y*z));
  vec2 square = vec2(dot(weights,x*x), dot(weights,y*y));
  vec2 extent = sqrt(max(vec2(1e-4), mid*mid - square));
  vec2 radius = ceil(max(extent, vec2(0.707106*r)));
  vec2 enclosing = vec2(max(radius.x, radius.y));
  radius = det < 0.0 ? min(enclosing, radius + 1.0) : enclosing;
  return floor(vec4(mid - radius, mid + radius + 15.0) / 16.0);
}
void main() {
  vec4 p = readRow(0), s = readRow(1), c = readRow(2), u = readRow(3), v = readRow(4);
  vec3 center = (p.xyz - origin) * axes;
  opacity = 1.0 / (1.0 + exp(-v.z));
  softness = max(exp(v.w), 0.0001);
  float support = 1.0 + log(max(255.00024*opacity - 1.0, 1e-20)) / softness;
  if (opacity < 1.0/255.0 || support <= 0.0 || (published && center.z <= near)) {
    gl_Position = vec4(2,2,2,1);
    return;
  }
  vec4 q = normalize(vec4(s.yzw, c.x));
  float w = q.x, x = q.y, y = q.z, z = q.w;
  vec3 a = vec3(1.0 - 2.0*(y*y+z*z), 2.0*(x*y+w*z), 2.0*(x*z-w*y));
  vec3 b = vec3(2.0*(x*y-w*z), 1.0 - 2.0*(x*x+z*z), 2.0*(y*z+w*x));
  uv = corner * (support + 0.00004 * max(1.0, support));
#ifdef PHOTOS
  world = p.xyz + a*(uv.x*exp(p.w)) + b*(uv.y*exp(s.x));
#endif
  a = (a*exp(p.w)) * axes;
  b = (b*exp(s.x)) * axes;
  if (published) bounds = publishedBounds(center, a, b);
  vec3 point = center + uv.x * a + uv.y * b;
  gl_Position = vec4(projection.xy * point.xy + projection.zw * point.z,
                     point.z - 2.0*near, point.z);
  rgb = c.yzw;
  gradU = u.xyz;
  gradV = vec3(u.w, v.xy);
}`;

const fragmentSource = `#version 300 es
precision highp float;
in vec2 uv;
flat in vec3 rgb, gradU, gradV;
flat in float opacity, softness;
flat in vec4 bounds;
uniform bool published;
uniform vec3 tileScale;
out vec4 color;
#ifdef PHOTOS
in vec3 world;
uniform bool guided;
uniform vec3 origin;
uniform vec4 sourceOrigin[4], sourceK[4];
uniform mat3 sourceBasis[4];
uniform highp sampler2D src0, src1, src2, src3;
vec3 samplePhoto(int i, vec2 uv) {
  if (i == 0) return textureLod(src0, uv, 0.0).rgb;
  if (i == 1) return textureLod(src1, uv, 0.0).rgb;
  if (i == 2) return textureLod(src2, uv, 0.0).rgb;
  return textureLod(src3, uv, 0.0).rgb;
}
// Reproject the surface point of this fragment. Downweight grazing,
// off-axis or inconsistent colors and retain learned RGB outside support.
vec3 projectPhotos(vec3 base) {
  vec3 sum = 6.0*base, ray = normalize(world-origin);
  float total = 6.0;
  for (int i=0; i<4; ++i) {
    vec3 v = world-sourceOrigin[i].xyz, p = v*sourceBasis[i];
    if (p.z <= sourceOrigin[i].w) continue;
    vec2 uv = sourceK[i].xy*p.xy/p.z + sourceK[i].zw;
    vec2 m = min(uv, 1.0-uv);
    float fade = smoothstep(0.0, 0.026, min(m.x,m.y));
    if (fade <= 0.0) continue;
    vec3 photo = samplePhoto(i,uv), delta = photo-clamp(base,0.0,1.0);
    vec3 r = normalize(v)-ray, t = origin-sourceOrigin[i].xyz;
    float weight = fade / ((0.0005+dot(r,r)+0.12*dot(t,t)/max(0.0001,dot(v,v))) *
                           (1.0+2.5*dot(delta,delta)));
    sum += weight*photo;
    total += weight;
  }
  return sum/total;
}
#endif
void main() {
  if (published) {
    vec2 tile = floor(vec2(gl_FragCoord.x, tileScale.z-gl_FragCoord.y)*tileScale.xy);
    if (any(lessThan(tile, bounds.xy)) || any(greaterThanEqual(tile, bounds.zw))) discard;
  }
  vec2 a = abs(uv);
  float d = max(0.8660254*a.x + 0.5*a.y, a.y) - 1.0;
  float alpha = min(opacity / (1.0 + exp(softness*d)), 0.99);
  if (alpha < 1.0/255.0) discard;
  vec3 base = rgb + uv.x*gradU + uv.y*gradV;
#ifdef PHOTOS
  if (guided) base = projectPhotos(base);
#endif
  color = vec4(base*alpha, alpha);
}`;

class Renderer {
  constructor(canvas, photos = false) {
    const gl = canvas.getContext("webgl2", {antialias:false, alpha:false, depth:false});
    if (!gl) throw Error("This viewer needs WebGL 2. Check hardware acceleration.");
    this.gl = gl;
    const program = gl.createProgram();
    for (const [type, source] of [[gl.VERTEX_SHADER, vertexSource], [gl.FRAGMENT_SHADER, fragmentSource]]) {
      const shader = gl.createShader(type);
      gl.shaderSource(shader, photos ? source.replace("#version 300 es", "#version 300 es\n#define PHOTOS") : source);
      gl.compileShader(shader);
      if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) throw Error(gl.getShaderInfoLog(shader));
      gl.attachShader(program, shader);
      gl.deleteShader(shader);
    }
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS)) throw Error(gl.getProgramInfoLog(program));
    gl.useProgram(program);
    const locations = new Map();
    this.uniform = name => {
      if (!locations.has(name)) locations.set(name, gl.getUniformLocation(program, name));
      return locations.get(name);
    };
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.ONE, gl.ONE_MINUS_SRC_ALPHA);
    const r = 1/Math.sqrt(3);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([2*r,0, r,1, -r,1, -2*r,0, -r,-1, r,-1]), gl.STATIC_DRAW);
    gl.enableVertexAttribArray(0);
    gl.vertexAttribPointer(0, 2, gl.FLOAT, false, 0, 0);
    gl.bindBuffer(gl.ARRAY_BUFFER, gl.createBuffer());
    gl.enableVertexAttribArray(1);
    gl.vertexAttribIPointer(1, 1, gl.UNSIGNED_INT, 0, 0);
    gl.vertexAttribDivisor(1, 1);
    if (gl.getExtension("EXT_color_buffer_float") || gl.getExtension("EXT_color_buffer_half_float")) {
      // Preserve negative and >1 spatial colors until final display conversion.
      this.target = gl.createFramebuffer();
      const buffer = gl.createRenderbuffer();
      gl.bindRenderbuffer(gl.RENDERBUFFER, buffer);
      gl.bindFramebuffer(gl.FRAMEBUFFER, this.target);
      gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.RENDERBUFFER, buffer);
    }
  }

  setScene(scene) {
    const {gl, uniform} = this;
    const {rows, background, published_v1} = scene;
    const height = Math.ceil(rows.length / 8192);
    if (height > gl.getParameter(gl.MAX_TEXTURE_SIZE)) throw Error("Scene exceeds GPU texture capacity.");
    const texture = gl.createTexture();
    gl.bindTexture(gl.TEXTURE_2D, texture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texStorage2D(gl.TEXTURE_2D, 1, gl.RGBA32F, 2048, height);
    // Upload only once. Orbiting transfers a 4-byte index per primitive.
    const lines = Math.floor(rows.length / 8192);
    if (lines) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, 0, 2048, lines, gl.RGBA, gl.FLOAT, rows);
    if (lines < height) gl.texSubImage2D(gl.TEXTURE_2D, 0, 0, lines, rows.length % 8192 / 4, 1,
                                          gl.RGBA, gl.FLOAT, rows.subarray(lines * 8192));
    if (gl.getError() !== gl.NO_ERROR) {
      gl.deleteTexture(texture);
      gl.bindTexture(gl.TEXTURE_2D, this.texture || null);
      throw Error("Could not upload this scene to the GPU.");
    }
    if (this.texture) gl.deleteTexture(this.texture);
    this.texture = texture;
    this.order = new DepthOrder(rows);
    gl.clearColor(...background, 1);
    gl.uniform1i(uniform("published"), published_v1);
  }

  render(camera, width, height, reSort) {
    const {gl, uniform, order, target} = this;
    const {origin, right, down, forward, projection, near} = camera;
    if (gl.canvas.width !== width || gl.canvas.height !== height || !this.initialized) {
      gl.canvas.width = width;
      gl.canvas.height = height;
      gl.viewport(0, 0, width, height);
      if (target) gl.renderbufferStorage(gl.RENDERBUFFER, gl.RGBA16F, width, height);
      this.initialized = true;
    }
    if (reSort) gl.bufferData(gl.ARRAY_BUFFER, order.sort(origin, forward), gl.DYNAMIC_DRAW);
    gl.uniformMatrix3fv(uniform("axes"), false, [...right, ...down, ...forward]);
    gl.uniform3fv(uniform("origin"), origin);
    gl.uniform4fv(uniform("projection"), projection);
    gl.uniform4fv(uniform("intrinsics"), camera.calibration);
    gl.uniform3f(uniform("tileScale"), camera.width/(16*width), camera.height/(16*height), height);
    gl.uniform1f(uniform("near"), near);
    gl.bindFramebuffer(gl.FRAMEBUFFER, target || null);
    gl.clear(gl.COLOR_BUFFER_BIT);
    gl.drawArraysInstanced(gl.TRIANGLE_FAN, 0, 6, order.ids.length);
    if (target) {
      gl.bindFramebuffer(gl.DRAW_FRAMEBUFFER, null);
      gl.blitFramebuffer(0, 0, width, height, 0, 0, width, height, gl.COLOR_BUFFER_BIT, gl.NEAREST);
    }
  }
}

// A standalone memory can carry calibrated JPEGs. Keep only the nearest
// four on the GPU and close each bitmap immediately after its upload.
class PhotoLayer {
  constructor(renderer, sources) {
    this.renderer = renderer;
    this.sources = sources;
    this.cache = new Map();
    this.enabled = true;
    const center = [0,1,2].map(i => sources.reduce((sum, s) => sum+s.origin[i], 0)/sources.length);
    const radii = sources.map(s => Math.hypot(...center.map((x,i) => x-s.origin[i])));
    this.radius = Math.max(1e-6, radii.sort((a,b) => a-b)[radii.length >> 1]);
  }

  release() {
    this.enabled = false;
    const {gl, uniform} = this.renderer;
    gl.uniform1i(uniform("guided"), 0);
    for (const texture of this.cache.values()) gl.deleteTexture(texture);
    this.cache.clear();
  }

  bind(camera) {
    const {gl, uniform} = this.renderer;
    if (!this.enabled) return;
    for (const s of this.sources) {
      const d = camera.origin.map((x,i) => x-s.origin[i]);
      const angle = camera.forward.reduce((sum,x,i) => sum+(x-s.axes[i+6])**2, 0);
      s.score = Math.hypot(...d)/this.radius + 0.75*angle;
    }
    const chosen = this.sources.sort((a,b) => a.score-b.score).slice(0,4);
    const ready = chosen.every(s => this.cache.has(s));
    gl.uniform1i(uniform("guided"), Number(ready));
    if (!ready) {
      if (!this.loading) {
        this.loading = true;
        this.load(chosen).catch(() => {
          if (this.enabled) {
            this.release();
            this.onFailure();
          }
        }).finally(() => {
          this.loading = false;
          if (this.enabled) this.onReady();
        });
      }
      return;
    }
    chosen.forEach((s,i) => {
      gl.activeTexture(gl.TEXTURE1+i);
      gl.bindTexture(gl.TEXTURE_2D, this.cache.get(s));
      gl.uniform1i(uniform("src"+i), i+1);
      gl.uniform4fv(uniform("sourceOrigin["+i+"]"), s.origin);
      gl.uniformMatrix3fv(uniform("sourceBasis["+i+"]"), false, s.axes);
      gl.uniform4fv(uniform("sourceK["+i+"]"), s.k);
    });
    gl.activeTexture(gl.TEXTURE0);
  }

  async load(chosen) {
    const {gl} = this.renderer;
    for (const [s,texture] of this.cache) {
      if (!chosen.includes(s)) { gl.deleteTexture(texture); this.cache.delete(s); }
    }
    for (const s of chosen) {
      if (!this.enabled || this.cache.has(s)) continue;
      const image = await createImageBitmap(new Blob([decodeBase64(s.data)], {type:"image/jpeg"}));
      try {
        if (!this.enabled || gl.isContextLost()) return;
        if (image.width > 960 || image.height > 960) throw Error("Texture too large.");
        const texture = gl.createTexture();
        if (!texture) throw Error("Texture allocation failed.");
        this.cache.set(s, texture);
        gl.activeTexture(gl.TEXTURE1);
        gl.bindTexture(gl.TEXTURE_2D, texture);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
        gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, image);
        if (gl.getError() !== gl.NO_ERROR) throw Error("Texture upload failed.");
      } finally {
        gl.activeTexture(gl.TEXTURE0);
        image.close();
      }
    }
  }
}
