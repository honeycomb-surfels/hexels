"""Check the iPad's V1 checkpoint metadata against a synthetic scene."""

import hashlib
import json
from pathlib import Path
import struct

import numpy as np
import pytest

from hexel_edge.tools.edge_bundle import synthetic
from hexel_edge.tools.verify_ipad_benchmark import DETAIL_RATES, verify


@pytest.fixture
def published_scene(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Create an independent device report for a 16 × 12 scene resized to 14 × 11."""
    bundle = tmp_path / "scene"
    manifest = synthetic(bundle, long_edge=16, steps=100, recipe_hint="detail")
    manifest.update(photometric_loss="published_v1", render_visibility="published_v1")
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    frames = manifest["frames"]
    training = [i for i, frame in enumerate(frames) if frame["split"] == "train"]
    assets = ["manifest.json", "parameters.f32", manifest["view_order_file"], *(f["image"] for f in frames)]
    fingerprint = hashlib.sha256(b"".join((bundle / name).read_bytes() for name in assets)).hexdigest()
    # Swift rounds the resized height of 10.5 up to 11.
    selection = {"training": training, "dimensions": [[14, 11]] * len(frames)}
    encoded = json.dumps(selection, sort_keys=True, separators=(",", ":")).encode()
    context = f"edge2:{fingerprint}:{hashlib.sha256(encoded).hexdigest()}"
    report = tmp_path / "report.json"
    report.write_text(json.dumps({
        "selected_training_frames": [frames[i]["name"] for i in training],
        "held_out_frames": [f["name"] for f in frames if f["split"] == "test"],
        "image_long_edge": 14, "bundle_fingerprint": fingerprint, "checkpoint_context": context,
        "initial_step": 0, "last_step": 100, "status": "completed", "battery_measurement_valid": False,
    }))
    params = np.fromfile(bundle / "parameters.f32", dtype="<f4")
    header = json.dumps({
        "schemaVersion": 1, "step": 100, "parameterCount": len(params), "context": context,
        "photometricLoss": "published_v1", "visibility": "published_v1",
        "learningRates": [.00016] * 3 + [.005] * 2 + [.001] * 4 + [.01] * 3 + [.005] * 6 + [.1, .01],
    }).encode()
    checkpoint = tmp_path / "model.hexstate"
    checkpoint.write_bytes(struct.pack("<I", len(header)) + header + params.tobytes() + bytes(2 * params.nbytes))
    return bundle, checkpoint, report


def split_checkpoint(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    end = 4 + struct.unpack_from("<I", data)[0]
    return json.loads(data[4:end]), data[end:]


def test_normalization_changes_only_context(published_scene: tuple[Path, Path, Path]) -> None:
    bundle, checkpoint, report = published_scene
    header, tensors = split_checkpoint(checkpoint)
    copy = checkpoint.with_suffix(".hextrain")
    verify(bundle, checkpoint, report, None, normalized_copy=copy)
    assert split_checkpoint(checkpoint) == (header, tensors)
    header["context"] = json.loads(report.read_text())["bundle_fingerprint"]
    assert split_checkpoint(copy) == (header, tensors)


@pytest.mark.parametrize(("field", "value", "error"), [
    ("photometricLoss", "mean_squared_error", "photometric loss"),
    ("visibility", "conservative", "visibility"),
    ("learningRates", DETAIL_RATES, "rates"),
    ("context", "edge2:wrong", "context"),
])
def test_mismatched_header(published_scene: tuple[Path, Path, Path], field: str, value: object, error: str) -> None:
    bundle, checkpoint, report = published_scene
    header, tensors = split_checkpoint(checkpoint)
    header[field] = value
    encoded = json.dumps(header).encode()
    checkpoint.write_bytes(struct.pack("<I", len(encoded)) + encoded + tensors)
    with pytest.raises(ValueError, match=error):
        verify(bundle, checkpoint, report, None)
