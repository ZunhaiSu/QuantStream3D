"""Export predicted points and source RGB as a colored PLY point cloud."""

from pathlib import Path

import numpy as np
from PIL import Image


def export_pointcloud(predictions, images, output, *, stride=4, percentile=50.0):
    if stride < 1 or not 0 <= percentile <= 100:
        raise ValueError("Require stride>=1 and a confidence percentile in [0,100]")
    with np.load(predictions, allow_pickle=False) as archive:
        if "pts3d_in_other_view" in archive:
            points, confidence = archive["pts3d_in_other_view"], archive["conf"]
        else:
            points, confidence = archive["world_points"], archive["world_points_conf"]
    if points.ndim == 5 and points.shape[0] == 1:
        points, confidence = points[0], confidence[0]
    if confidence.shape == (*points.shape[:-1], 1):
        confidence = confidence[..., 0]
    if points.ndim != 4 or points.shape[-1] != 3 or confidence.shape != points.shape[:-1]:
        raise ValueError("Expected one sequence of [S,H,W,3] points and [S,H,W] confidence")
    files = sorted(
        path for path in Path(images).iterdir() if path.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    if len(files) != len(points):
        raise ValueError("RGB count must match the exact input sequence used for inference")
    height, width = points.shape[1:3]
    colors = []
    for path in files:
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
            colors.append(np.asarray(rgb)[::stride, ::stride])
    points = points[:, ::stride, ::stride].reshape(-1, 3)
    confidence = confidence[:, ::stride, ::stride].reshape(-1)
    colors = np.stack(colors).reshape(-1, 3)
    valid = np.isfinite(points).all(1) & np.isfinite(confidence)
    if not valid.any():
        raise ValueError("No finite points and confidence values")
    valid &= confidence >= np.percentile(confidence[valid], percentile)
    points, colors = points[valid], colors[valid]
    target = Path(output)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w") as stream:
        stream.write(
            "ply\nformat ascii 1.0\ncomment QuantStream3D visualization\n"
            f"element vertex {len(points)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n"
        )
        np.savetxt(
            stream,
            np.concatenate([points, colors], axis=1),
            fmt=["%.7g"] * 3 + ["%d"] * 3,
        )
    return len(points)
