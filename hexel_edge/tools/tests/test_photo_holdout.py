"""Verify camera alignment and separation of training and test images."""

import json
from pathlib import Path

import numpy as np
import pytest

from hexel_edge.tools.photo_holdout import attach, fit_alignment


def make_inputs(root: Path, format_name: str = "manifest.json") -> tuple[Path, Path]:
    """Prepare a train-only fit and a benchmark in a rotated, scaled world."""
    scene, reference = root / "photos", root / "reference"
    scene.mkdir()
    reference.mkdir()
    poses = np.repeat(np.eye(4)[None], 4, axis=0)
    poses[:, :3, 3] = [[1, 2, 3], [2, 4, 1], [0, 4, 3], [8, -1, 2]]
    train = []
    for i in (2, 0, 1):
        path = f"local-{i}.png"
        (scene / path).write_bytes(bytes([i]))
        train.append({"name": f"{i}.png", "image": path, "split": "train",
                      "camera_to_world": poses[i].ravel().tolist()})
    (scene / "parameters.f32").write_bytes(b"photo seeds")
    np.array([2, 1, 0, 1], dtype="<u4").tofile(scene / "view_order.u32")
    (scene / "manifest.json").write_text(json.dumps({
        "frames": train, "parameters_file": "parameters.f32", "view_order_file": "view_order.u32",
    }))

    rotation = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]])
    poses[:, :3, :3] = rotation
    poses[:, :3, 3] = 2.5 * poses[:, :3, 3] @ rotation.T + [7, -8, 2]
    frames = [{"name": str(i), "image": f"{i}.png", "split": "train" if i < 3 else "test",
               "camera_to_world": pose.ravel().tolist()} for i, pose in enumerate(poses)]
    if format_name == "reference_poses.json":
        for frame in frames:
            frame["name"] = frame.pop("image")
    (reference / format_name).write_text(json.dumps({"frames": frames}))
    if format_name == "manifest.json":
        for i in range(3):
            (reference / f"{i}.png").write_bytes(bytes([i]))
    (reference / "3.png").write_bytes(b"reserved")
    return scene, reference


@pytest.mark.parametrize("format_name", ["manifest.json", "reference_poses.json"])
def test_only_heldout_cameras_are_transformed(tmp_path: Path, format_name: str) -> None:
    scene, reference = make_inputs(tmp_path, format_name)
    output = tmp_path / "result"
    originals = None
    if format_name == "reference_poses.json":
        originals = tmp_path / "originals"
        originals.mkdir()
        for i in range(3):
            (originals / f"{i}.png").write_bytes(bytes([i]))
    attach(scene, reference, output, training_originals=originals)
    result = json.loads((output / "manifest.json").read_text())
    assert result["frames"][:-1] == json.loads((scene / "manifest.json").read_text())["frames"]
    for file in scene.iterdir():
        if file.name != "manifest.json":
            assert (output / file.name).read_bytes() == file.read_bytes()
    held = result["frames"][-1]
    assert held["split"] == "test" and (output / held["image"]).read_bytes() == b"reserved"
    expected = np.eye(4)
    expected[:3, 3] = [8, -1, 2]
    np.testing.assert_allclose(np.reshape(held["camera_to_world"], (4, 4)), expected, atol=1e-10)
    assert result["provenance"]["evaluation_alignment"]["scale_to_reference"] == pytest.approx(2.5)
    with pytest.raises(FileExistsError):
        attach(scene, reference, output)


@pytest.mark.parametrize("problem", ["swapped", "renamed_test", "overlap", "missing"])
def test_training_files_and_split_must_match(tmp_path: Path, problem: str) -> None:
    scene, reference = make_inputs(tmp_path)
    output = tmp_path / "result"
    if problem == "swapped":
        (scene / "local-0.png").write_bytes(bytes([1]))
        (scene / "local-1.png").write_bytes(bytes([0]))
        error = "unmodified"
    elif problem == "renamed_test":
        (scene / "local-1.png").write_bytes((reference / "3.png").read_bytes())
        error = "unmodified"
    elif problem == "overlap":
        (reference / "3.png").write_bytes((reference / "1.png").read_bytes())
        error = "also occurs in training"
    else:
        (reference / "1.png").unlink()
        error = "Missing or unsafe"
    with pytest.raises(ValueError, match=error):
        attach(scene, reference, output)
    assert not output.exists()


@pytest.mark.parametrize("order", [np.array([0, 3], dtype="<u4").tobytes(), bytes(5)])
def test_invalid_training_order_is_rejected(tmp_path: Path, order: bytes) -> None:
    scene, reference = make_inputs(tmp_path)
    (scene / "view_order.u32").write_bytes(order)
    with pytest.raises(ValueError, match="view order"):
        attach(scene, reference, tmp_path / "result")


def test_ambiguous_training_poses_are_rejected() -> None:
    positions = np.arange(12).reshape(4, 3)
    with pytest.raises(ValueError, match="collinear"):
        fit_alignment(positions, positions)
