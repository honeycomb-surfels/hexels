"""Append held-out benchmark views in a photo reconstruction's coordinate system."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np


def fit_alignment(estimated: np.ndarray, reference: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Fit reference = scale * R @ estimated + translation for paired N×3 centers."""
    if (estimated.shape != reference.shape or estimated.ndim != 2 or estimated.shape[1] != 3
            or len(estimated) < 3 or not np.isfinite([estimated, reference]).all()):
        raise ValueError("Need at least three finite paired camera positions")
    a, b = estimated.mean(axis=0), reference.mean(axis=0)
    x, y = estimated - a, reference - b
    u, singular, vt = np.linalg.svd(y.T @ x)
    if singular[1] <= 1e-8 * singular[0]:
        raise ValueError("Cannot align a collinear trajectory")
    signs = np.array([1., 1., np.sign(np.linalg.det(u @ vt))])
    rotation = (u * signs) @ vt
    scale = float(singular @ signs / np.sum(x * x))
    return scale, rotation, b - scale * (rotation @ a)


def centers(frames: list[dict]) -> np.ndarray:
    """Read camera centers from row-major camera-to-world matrices."""
    poses = np.asarray([f["camera_to_world"] for f in frames], dtype=np.float64)
    return poses.reshape(len(frames), 4, 4)[:, :3, 3]


def asset(root: Path, relative: str) -> Path:
    """Require a regular file inside its input bundle."""
    path = root / relative
    if (Path(relative).is_absolute() or ".." in Path(relative).parts
            or not path.resolve().is_relative_to(root.resolve()) or not path.is_file()):
        raise ValueError(f"Missing or unsafe bundle asset: {relative}")
    return path


def photo_digest(path: Path) -> bytes:
    """Hash a photo without holding the roll in memory."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.digest()


def attach(scene: Path, reference: Path, output: Path, *, training_originals: Path | None = None) -> None:
    """Copy the photo fit inputs unchanged and transform only evaluation cameras."""
    if output.exists():
        raise FileExistsError(output)
    model = json.loads(asset(scene, "manifest.json").read_text())
    if (reference / "manifest.json").exists():
        frames = json.loads(asset(reference, "manifest.json").read_text())["frames"]
    else:
        # DTU's evaluation folder names the images directly and omits training pixels.
        poses = json.loads(asset(reference, "reference_poses.json").read_text())["frames"]
        frames = [dict(f, image=f["name"]) for f in poses]
    known = {Path(f["image"]).name: f for f in frames if f["split"] == "train"}
    held = [f for f in frames if f["split"] == "test"]
    if (len({Path(f["image"]).name for f in frames}) != len(frames)
            or not held or len(known) + len(held) != len(frames)):
        raise ValueError("Reference requires unique photo basenames and explicit train/test splits")
    training = model["frames"]
    names = [f["name"] for f in training]
    if (set(names) != set(known) or len(training) != len(known)
            or any(f["split"] != "train" for f in training)):
        raise ValueError("Photo bundle must contain exactly the reference training photos")
    order_path = asset(scene, model["view_order_file"])
    order = np.fromfile(order_path, dtype="<u4")
    if order.nbytes != order_path.stat().st_size or not order.size or order.max() >= len(training):
        raise ValueError("Original view order must address only training photos")

    src, dst = centers(training), centers([known[n] for n in names])
    scale, r, t = fit_alignment(src, dst)
    rms = np.sqrt(np.mean(np.sum((scale * src @ r.T + t - dst)**2, axis=1)))
    model.setdefault("provenance", {})["evaluation_alignment"] = {
        "method": "training centers only; inverse similarity applied to test cameras only",
        "training_views": len(src), "reference_center_rms": float(rms), "scale_to_reference": scale,
        "alignment_rotation": r.tolist(), "alignment_translation": t.tolist(),
    }

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        pending = Path(temporary) / "scene"
        files = [model["parameters_file"], model["view_order_file"], *(f["image"] for f in training)]
        for relative in files:
            source = asset(scene, relative)
            target = pending / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        # Names identify cameras, but only the actual files can establish split isolation.
        training_hashes = set()
        for frame in training:
            name = frame["name"]
            original = (asset(reference, known[name]["image"]) if training_originals is None
                        else asset(training_originals, name))
            digest = photo_digest(pending / frame["image"])
            if digest != photo_digest(original):
                raise ValueError(f"Expected the unmodified training photo for {name}")
            training_hashes.add(digest)
        (pending / "heldout").mkdir()
        for frame in held:
            pose = np.array(frame["camera_to_world"], dtype=np.float64).reshape(4, 4)
            pose[:3, :3] = r.T @ pose[:3, :3]
            pose[:3, 3] = r.T @ (pose[:3, 3] - t) / scale
            name = Path(frame["image"]).name
            image = "heldout/" + name
            shutil.copyfile(asset(reference, frame["image"]), pending / image)
            if photo_digest(pending / image) in training_hashes:
                raise ValueError(f"Reserved photo {name} also occurs in training")
            model["frames"].append(dict(frame, name=name, image=image, camera_to_world=pose.ravel().tolist()))
        (pending / "manifest.json").write_text(json.dumps(model, indent=2, allow_nan=False) + "\n")
        pending.rename(output)
    logging.info("Aligned %d training centers, RMS %.6f, reserved %d views", len(src), rms, len(held))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path, help="Unpaired photo registration bundle")
    parser.add_argument("reference", type=Path, help="Folder with manifest.json or reference_poses.json and test photos")
    parser.add_argument("output", type=Path, help="New evaluation bundle directory")
    parser.add_argument("--training-originals", type=Path,
                        help="Folder of original training files by basename if absent from reference")
    logging.basicConfig(level=logging.INFO)
    args = parser.parse_args()
    attach(args.scene, args.reference, args.output, training_originals=args.training_originals)
