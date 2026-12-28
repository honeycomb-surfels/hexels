import assert from "node:assert/strict";
import {readFileSync} from "node:fs";
import {createRequire} from "node:module";
import {test} from "node:test";
import {runInThisContext} from "node:vm";

// Browser scripts stay usable from file:// without a bundler or HTTP server.
const api = runInThisContext(readFileSync(new URL("scene.js", import.meta.url), "utf8") +
                             "\n({loadScene, DepthOrder, example, openingCamera});");

function exportBuffer(change = () => {}) {
  const {background, frames, rows} = api.example();
  const meta = {background, frames, version:1, primitive_count:rows.length/20};
  change(meta, rows);
  const data = JSON.stringify(meta);
  const length = Math.ceil(data.length/4)*4;
  const bytes = new Uint8Array(12 + length + rows.byteLength);
  bytes.set(new TextEncoder().encode("HEXVIEW1"));
  new DataView(bytes.buffer).setUint32(8, length, true);
  bytes.set(new TextEncoder().encode(data.padEnd(length)), 12);
  bytes.set(new Uint8Array(rows.buffer), 12+length);
  return bytes.buffer;
}

test("accept V1 rows without copying", () => {
  const buffer = exportBuffer();
  const result = api.loadScene(buffer);
  assert.equal(result.rows.buffer, buffer);
  assert.deepEqual(result.rows, api.example().rows);
  assert.equal(result.frames.length, 3);
});

test("start among similar cameras without reordering them", () => {
  const [a,b,c] = api.example().frames;
  const frames = [a,b,c,b,b,b];
  assert.equal(api.openingCamera([a,b,c]), 0);
  assert.equal(api.openingCamera(frames), 1);
  assert.deepEqual(frames, [a,b,c,b,b,b]);
});

test("reject truncated, incompatible and nonfinite scenes", () => {
  const blob = exportBuffer();
  assert.throws(() => api.loadScene(blob.slice(0, -1)));
  assert.throws(() => api.loadScene(blob.slice(1)));
  for (const change of [
    m => m.version++,
    m => m.primitive_count++,
    m => m.frames[0].camera_to_world[0] = -1,
    m => m.frames[0].intrinsics[0] = 0,
    (_, rows) => rows[0] = NaN,
    (_, rows) => rows.fill(0,5,9),
    (_, rows) => rows[19] = 91,
  ]) assert.throws(() => api.loadScene(exportBuffer(change)));
});

test("signed depths, tie order and camera changes", () => {
  const z = [-2, 0, 1, 0.5, 1, -4, -0, 4.25];
  const rows = new Float32Array(20*z.length);
  z.forEach((depth, i) => rows[20*i+2] = depth);
  const order = new api.DepthOrder(rows);
  for (const direction of [1,-1,1]) {
    const ids = order.sort([0,0,0], [0,0,direction]);
    const expected = [...z.keys()].sort((i,j) => direction*(z[j]-z[i]) || j-i);
    assert.deepEqual([...ids], expected);
  }
});

test("WebGL compositing and camera controls", {skip: !process.env.WEBGL_TEST}, async () => {
  const {chromium} = createRequire(import.meta.url)("playwright");
  const browser = await chromium.launch({executablePath:process.env.CHROMIUM_PATH,
    args:["--use-angle=swiftshader","--enable-unsafe-swiftshader"]});
  try {
    const page = await browser.newPage();
    await page.goto(new URL("index.html", import.meta.url).href);
    // A red plane at z=2 covers a blue plane at z=3 with opacity 0.5.
    const input = exportBuffer(({frames}, rows) => {
      frames[0].camera_to_world = [1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1];
      for (let i = 0; i < rows.length; i += 20) rows[i+18] = -20;
      rows.set([0,0,2, 0,0, 1,0,0,0, 1,0,0, 0,0,0, 0,0,0, 0,4]);
      rows.set([0,0,3, 0,0, 1,0,0,0, 0,0,1, 0,0,0, 0,0,0, 8,4], 20);
    });
    await page.locator("#file").setInputFiles({name:"test.hexview", mimeType:"application/octet-stream",
      buffer:Buffer.from(input)});
    await page.waitForFunction(() => document.querySelector("#info").textContent.startsWith("test.hexview"));
    const [r,g,b,error] = await page.evaluate(() => new Promise(resolve => {
      selectCamera(0);
      requestAnimationFrame(() => {
        const {gl} = renderer, pixel = new Uint8Array(4);
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER, null);
        gl.readPixels(canvas.width>>1, canvas.height>>1, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
        resolve([pixel[0],pixel[1],pixel[2],gl.getError()]);
      });
    }));
    assert.equal(error, 0);
    assert.ok(Math.abs(r-128) <= 2 && g < 2 && Math.abs(b-126) <= 2);
    await page.locator("#next").click();
    assert.equal(await page.locator("#number").textContent(), "2 / 3");
  } finally {
    await browser.close();
  }
});

test("phone gestures, focused viewing and bad-file recovery", {skip: !process.env.WEBGL_TEST}, async () => {
  const {chromium} = createRequire(import.meta.url)("playwright");
  const browser = await chromium.launch({executablePath:process.env.CHROMIUM_PATH,
    args:["--use-angle=swiftshader","--enable-unsafe-swiftshader"]});
  try {
    const page = await browser.newPage({viewport:{width:390,height:844}, hasTouch:true, isMobile:true});
    const network = [];
    page.on("request", req => { if (/^https?:/.test(req.url())) network.push(req.url()); });
    await page.goto(new URL("index.html", import.meta.url).href);
    // The canvas is fitted on the first animation frame. Wait for that
    // frame before dispatching touches at the center of the rendered scene.
    await page.waitForFunction(() => !pending && canvas.style.width && canvas.clientHeight > 0);
    const rect = await page.locator("canvas").boundingBox();
    const y = rect.y + rect.height / 2;
    const client = await page.context().newCDPSession(page);
    const touch = (type, xs) => client.send("Input.dispatchTouchEvent", {
      type, touchPoints:xs.map((x,id) => ({x, y, id}))
    });
    await touch("touchStart", [130,230]);
    await touch("touchMove", [80,280]);
    await touch("touchEnd", []);
    await page.waitForFunction(() => pointers.size === 0 && zoom > 1.9);
    await touch("touchStart", [195]);
    await touch("touchMove", [255]);
    await touch("touchEnd", []);
    await page.waitForFunction(() => offsetX > 30 && yaw === 0);
    await page.locator("#reset").tap();
    assert.deepEqual(await page.evaluate(() => [zoom,offsetX,offsetY]), [1,0,0]);
    await page.touchscreen.tap(195, y);
    await page.waitForSelector("footer", {state:"hidden"});
    await page.locator("#focus").tap();
    await page.locator("#next").tap();
    await page.locator("#file").setInputFiles({name:"broken.hexview",mimeType:"application/octet-stream",
      buffer:Buffer.from("invalid")});
    await page.waitForSelector("#error");
    await page.locator("#close").tap();
    assert.equal(await page.locator("#number").textContent(), "2 / 3");
    await page.locator("canvas").press("ArrowRight");
    assert.ok(await page.evaluate(() => yaw < 0));
    assert.deepEqual(network, []);
  } finally {
    await browser.close();
  }
});

test("standalone memory projects textures only on visible hexels", {skip: !process.env.WEBGL_TEST}, async () => {
  const {chromium} = createRequire(import.meta.url)("playwright");
  const browser = await chromium.launch({executablePath:process.env.CHROMIUM_PATH,
    args:["--use-angle=swiftshader","--enable-unsafe-swiftshader"]});
  try {
    const page = await browser.newPage({viewport:{width:450,height:720}});
    const input = exportBuffer((meta, rows) => {
      const view = {...meta.frames[0], camera_to_world:[1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]};
      meta.frames = Array(5).fill(view);
      meta.background = [0,0,0];
      for (let i=0; i<rows.length; i+=20) rows[i+18] = -20;
      rows.set([0,0,2, -2,-2, 1,0,0,0, 1,0,0, 0,0,0, 0,0,0, 8,4]);
    });
    const textures = await page.evaluate(() => {
      const canvas = document.createElement("canvas");
      canvas.width = canvas.height = 32;
      const ctx = canvas.getContext("2d");
      ctx.fillStyle = "#00ff00";
      ctx.fillRect(0,0,32,32);
      const data = canvas.toDataURL("image/jpeg").split(",")[1];
      return JSON.stringify(Array.from({length:5}, (_,index) => ({index,data})));
    });
    const source = name => readFileSync(new URL(name, import.meta.url), "utf8");
    const body = source("index.html").split("<body>")[1].split("</body>")[0];
    const scripts = ["scene.js","renderer.js","viewer.js"].map(source).join("\n");
    await page.setContent(`<!doctype html><meta http-equiv="Content-Security-Policy"
      content="default-src 'none'; img-src data:; script-src 'nonce-dGVzdA=='; style-src 'nonce-dGVzdA=='">
      <style nonce="dGVzdA==">${source("style.css")}</style><body>${body}
      <template id="memory">${Buffer.from(input).toString("base64")}</template>
      <template id="textures">${textures}</template>
      <script nonce="dGVzdA==">${scripts}</script></body>`);
    await page.waitForFunction(() => photos && photos.cache.size === 4 && !photos.loading);
    const pixels = () => page.evaluate(() => new Promise(resolve => {
      draw();
      requestAnimationFrame(() => {
        const {gl} = renderer, rgba = new Uint8Array(4);
        const read = (x,y) => {
          gl.readPixels(x,y,1,1,gl.RGBA,gl.UNSIGNED_BYTE,rgba);
          return [...rgba].slice(0,3);
        };
        gl.bindFramebuffer(gl.READ_FRAMEBUFFER,null);
        resolve([read(canvas.width>>1,canvas.height>>1),read(0,0),gl.getError()]);
      });
    }));
    const [[r,g,b],corner,error] = await pixels();
    assert.ok(g > 235 && r < 20 && b < 20);
    assert.deepEqual(corner,[0,0,0]);
    assert.equal(error,0);
    await page.locator("#appearance").click();
    assert.ok((await pixels())[0][0] > 240);
    assert.equal(await page.evaluate(() => photos.cache.size), 0);
    await page.locator("#file").setInputFiles({name:"scene.hexview",mimeType:"application/octet-stream",
      buffer:Buffer.from(input)});
    await page.waitForFunction(() => !photos && document.querySelector("#appearance").hidden);
    assert.ok((await pixels())[0][0] > 240);
  } finally {
    await browser.close();
  }
});
