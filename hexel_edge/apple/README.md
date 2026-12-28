# Hexel Edge Apple engine

The Swift package trains and renders fixed sets of V1 Hexels on macOS 14+
and iOS/iPadOS 18+. The CPU bins and depth-sorts the primitives. Metal
renders the scene and optimizes 20 parameters per Hexel with Adam. The [iOS app](iOS/README.md) adds photo registration,
ARKit capture and an interactive preview.

## Build and verify on Mac

Run from `hexel_edge/` on an Apple silicon Mac with full Xcode selected.

```bash
swift build -c release --package-path apple --product hexels-bench
swift run -c release --package-path apple hexels-tests --require-metal
```

The tests compare Metal with an independent double-precision renderer, check
gradients by finite differences and exercise geometry and checkpoint recovery.
They use synthetic inputs. `--require-metal` fails if the GPU is unavailable.

## Prepared scene format

Use the [preparation tools](../tools/README.md) or import photos in the iOS app.
A schema 1 bundle contains these files.

| File | Contents |
| --- | --- |
| `manifest.json` | Variant `v1`, parameter layout `hexels_v1_log_wxyz_20`, calibration and a `train` or `test` split for every frame |
| `parameters.f32` | 20 little-endian Float32 values per Hexel |
| `view_order.u32` | Little-endian UInt32 indices into the frame list, training views only |
| Images | RGB frames matching the declared dimensions and calibration |

Intrinsics are `[fx, fy, cx, cy]`. Camera-to-world matrices are row-major
with axes pointing right, down and forward. For V1 paper checkpoints, set
`render_visibility` to `published_v1` for the original tile and near-plane
rules. Set `photometric_loss` to `published_v1` for the 0.8 L1 + 0.2 DSSIM
objective, 11-pixel Gaussian window and associated learning rates.

## Train, render and export

Set `BUNDLE` to the scene folder. Each command needs a fresh output directory.

```bash
bin="$(swift build -c release --package-path apple --show-bin-path)/hexels-bench"
"$bin" inspect --bundle "$BUNDLE"
"$bin" train --bundle "$BUNDLE" --output run --steps 1000
checkpoint=run/checkpoint.hextrain
"$bin" render --bundle "$BUNDLE" --resume "$checkpoint" --output views
"$bin" photo-render --bundle "$BUNDLE" --resume "$checkpoint" --output guided
"$bin" surface --bundle "$BUNDLE" --resume "$checkpoint" --output mesh
"$bin" export --bundle "$BUNDLE" --resume "$checkpoint" --output viewer-file
```

- `render` uses learned appearance. `photo-render` also projects four nearby
  training photos at the predicted depth. Its timings include texture loading.
  Standalone PSNR uses raw RGB floats. Photo-guided scores and PNG exports
  clamp RGB to [0, 1].
- [`score-device`](../tools/README.md#check-an-existing-iphone-or-ipad-fit-on-mac)
  renders a saved all-view iPhone or iPad fit on Mac. It scores both modes
  with clamped RGB and reports per-camera, mean and pooled PSNR.
- `surface` fuses predicted median depths into `mesh/surface.obj` and
  `mesh/surface.ply`. PLY stores vertex colors sampled from training photos.
  OBJ contains geometry only. Neither file includes a UV texture atlas.
- Open `viewer-file/scene.hexview` in the [browser or Android viewer](../viewer/README.md)
  to explore the learned colors and camera poses without the training photos.

To continue training, pass `--resume` to `train` with the same bundle, mode
and recipe. `--steps` counts additional updates. The checkpoint preserves
parameters, optimizer moments, rates, step and scene identity.
