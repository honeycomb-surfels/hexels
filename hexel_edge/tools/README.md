# Local scene preparation and verification

These tools prepare calibrated scenes on Mac and analyze device reports.
For uncalibrated photos, start with the [iOS app](../apple/iOS/README.md).

Use Python 3.11 or newer from the `hexel_edge` directory.

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r tools/requirements-dev.txt
.venv/bin/python tools/edge_bundle.py --synthetic --long-edge 32 \
  --output outputs/synthetic32
```

Use this command for undistorted COLMAP images and a text or binary
`PINHOLE` or `SIMPLE_PINHOLE` model.

```bash
.venv/bin/python tools/edge_bundle.py --source PATH_TO_SCENE \
  --format colmap --images images --long-edge 640 --max-points 20000 \
  --output outputs/my_scene
```

Use `--colmap-model sparse/1` to choose a specific component. Camera records
must match the source images. The tool triangulates points and samples colors
from training tracks only. The supplied poses may still depend on all views.

To download and prepare DTU Scan 24, run the following commands.

```bash
.venv/bin/python tools/fetch_dtu_subset.py \
  --revision 70ec15cd824556d17493e1c18e7e6c8b79f3ad94 --output data/scan24
.venv/bin/python tools/edge_bundle.py --source data/scan24 --format dtu \
  --long-edge 640 --max-points 20000 --hull-resolution 48 \
  --output outputs/scan24_640
```

The downloader checks the files against a pinned revision. The preparation
tool reserves test cameras by name before sampling training views. The
command above initializes a coarse shape from silhouettes. For feature-based
initialization, install `tools/requirements-quality.txt` and see
`edge_bundle.py --help`.

## Verify a device benchmark

`verify_ipad_benchmark.py` checks the checkpoint against the input bundle
and device report. For a Mac replay, it can write a copy with a normalized
header while preserving the tensors. `summarize_device_benchmark.py` computes
image metrics and checks whether the device stayed unplugged. Install
`tools/requirements-analysis.txt` for plots. Both scripts accept `--help`.

## Tests

Run the app tests from the repository root.

```bash
hexel_edge/.venv/bin/python -m pytest -q hexel_edge/tools/tests
```

## Score a photo-only reconstruction

Reserve the test images before registration. In the development app, choose
**Automatic** and import only the training images **from Files** with their
original basenames. The Photos picker renames files. Copy the entire
`Library/Application Support/HexelsEdge/Captures/<UUID>/scene` folder from
the app data container for `PHOTO_SCENE`. Use a reference bundle containing
`manifest.json` and the original images for `REFERENCE_BUNDLE`. For a
`reference_poses.json` folder with test images only, add
`--training-originals PATH_TO_TRAIN_PHOTOS` to the first command.

Run from `hexel_edge` with fresh output directories.

```bash
.venv/bin/python tools/photo_holdout.py PHOTO_SCENE REFERENCE_BUNDLE outputs/paired
swift run -c release --package-path apple hexels-bench train \
  --bundle outputs/paired --steps 5000 --output outputs/photo-fit \
  --memory-mib 512 --max-intersections 4000000
swift run -c release --package-path apple hexels-bench photo-render \
  --bundle outputs/paired --resume outputs/photo-fit/checkpoint.hextrain \
  --output outputs/photo-views --memory-mib 512 --max-intersections 4000000
```

The alignment uses training cameras only. Keep the original filenames
and image bytes. Exclude duplicates across splits. Use the paired bundle
for both training and scoring on the Mac.

### Check an existing iPhone or iPad fit on Mac

Copy the original photo-only scene and its saved checkpoint to the Mac.
Run the pairing command above to create `outputs/paired`. Use the effective
training long edge recorded in the device report, for example 960 pixels.

```bash
swift run -c release --package-path apple hexels-bench score-device \
  --bundle PHOTO_SCENE --resume PHOTO_SCENE/checkpoint.hexstate \
  --evaluation outputs/paired --long-edge 960 --max-intersections 4000000 \
  --output outputs/device-score
```

The command checks the scene and checkpoint, then scores the held-out
views at source resolution. It reports raw and photo-assisted PSNR separately.
