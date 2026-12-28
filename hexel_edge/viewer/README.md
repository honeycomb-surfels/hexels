# Hexel Edge viewer

Open [index.html](index.html) from a local copy of this folder in a WebGL 2
browser. Choose **Open scene** or drop a `.hexview` file onto the page.
The viewer works offline.

- Drag to orbit. Pinch or scroll to zoom in, then drag to pan.
- Use the slider to switch cameras. **Reset view** returns to the selected camera.
- Tap to hide or show controls. With the scene focused, use the arrow keys
  to move, **+** and **−** to zoom, **Home** to reset and **Esc** to show controls.

## Export and share

A `.hexview` file contains scene geometry, Hexel colors and camera poses.
It excludes the original photos, but the scene may still be recognizable.
The [Android app](../android/README.md) opens the same format.

The [iPhone and iPad app](../apple/iOS/README.md) can also export a
standalone HTML page. **Include photo texture** embeds up to 24 resized
training photos that anyone with the file can extract.

To export a checkpoint with the [Mac CLI](../apple/README.md), use the
same mode and recipe as training.

```sh
hexels-bench export --bundle "$BUNDLE" --resume "$CHECKPOINT" --output "$OUTPUT"
```

Open `$OUTPUT/scene.hexview`. Omitting `--resume` exports the initial scene.

## Tests

From `hexel_edge/`, run `node --test viewer/test.mjs`. For WebGL tests,
install Playwright and Chromium and run `WEBGL_TEST=1 node --test viewer/test.mjs`.
Set `CHROMIUM_PATH` to select a browser executable.
