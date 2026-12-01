"""Explicit local dependency and checkpoint loading; no automatic downloads."""

import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from .checkpoints import load_state


def load_model(upstream, checkpoint, device="cuda"):
    source = Path(upstream).expanduser().resolve() / "src"
    if not (source / "streamvggt/models/streamvggt.py").is_file():
        raise ValueError("--upstream must point to a StreamVGGT checkout")
    sys.path.insert(0, str(source))
    from streamvggt.models.streamvggt import StreamVGGT

    model = StreamVGGT()
    state = load_state(checkpoint)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def load_images(directory, device="cuda", height=518, width=518):
    """Example input convention: resize RGB to a fixed patch-aligned rectangle.

    This is an example, not a replacement for benchmark-specific crop/resize.
    """
    if min(height, width) <= 0 or height % 14 or width % 14:
        raise ValueError("Image height/width must be positive multiples of 14")
    files = sorted(
        p for p in Path(directory).iterdir() if p.suffix.lower() in (".png", ".jpg", ".jpeg")
    )
    if not files:
        raise ValueError("No image files found")
    views = []
    for path in files:
        with Image.open(path) as image:
            rgb = image.convert("RGB").resize((width, height), Image.Resampling.BICUBIC)
            array = np.asarray(rgb, dtype=np.float32).copy() / 255
        views.append({"img": torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(device)})
    return views


def save_predictions(path, result):
    keys = ("camera_pose", "depth", "depth_conf", "pts3d_in_other_view", "conf")
    arrays = {
        key: torch.cat([row[key].detach().cpu() for row in result.ress], 0).numpy() for key in keys
    }
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Nonfinite predictions; no sanitization or partial export")
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    np.savez(target, **arrays)
