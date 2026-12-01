"""Convert actual upstream dataset samples to the small training NPZ contract.

The supplied factory must return a native StreamVGGT multi-view dataset.
Example: --factory my_dataset:build_train --upstream /path/to/StreamVGGT
"""

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", required=True)
    p.add_argument(
        "--factory", required=True, help="module:function returning a configured original dataset"
    )
    p.add_argument("--count", type=int, required=True)
    p.add_argument("--output", default="data/clips")
    p.add_argument("--input-range", choices=["minus-one-one", "zero-one"], required=True)
    a = p.parse_args()
    if a.count < 1:
        p.error("Positive clip count required")
    sys.path.insert(0, str(Path(a.upstream).resolve() / "src"))
    module, function = a.factory.split(":", 1)
    dataset = getattr(importlib.import_module(module), function)()
    if a.count > len(dataset):
        raise ValueError("Requested count exceeds actual dataset length")
    root = Path(a.output)
    root.mkdir(parents=True, exist_ok=False)
    files = []
    for index in range(a.count):
        views = dataset[index]
        images = torch.stack([v["img"] for v in views])
        masks = torch.stack([torch.as_tensor(v["valid_mask"], dtype=torch.bool) for v in views])
        if a.input_range == "minus-one-one":
            if images.min() < -1 or images.max() > 1:
                raise ValueError("Declared upstream ImgNorm range violated")
            images = (images + 1) / 2
        if not torch.isfinite(images).all() or images.min() < 0 or images.max() > 1:
            raise ValueError("Expected finite [0,1] images after exactly one conversion")
        name = f"clip_{index:06d}.npz"
        np.savez(root / name, images=images.numpy().astype(np.float32), valid_mask=masks.numpy())
        files.append(name)
    (root / "manifest.json").write_text(json.dumps(files, indent=2) + "\n")
    print(f"Exported {len(files)} clips with original dataset masks and ordering")


if __name__ == "__main__":
    main()
