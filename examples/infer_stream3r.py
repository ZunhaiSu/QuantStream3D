"""STream3R inference with a real packed QuantStream3D cache."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from quantstream3d.stream3r import Stream3RQuantizedCache, infer_stream3r, load_stream3r
from quantstream3d.upstream import load_images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--upstream", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--backend", choices=["torch", "triton"], default="torch")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--height", type=int, default=518)
    parser.add_argument("--width", type=int, default=518)
    parser.add_argument("--output", default="outputs/stream3r.npz")
    args = parser.parse_args()
    model = load_stream3r(args.upstream, args.checkpoint, args.device).requires_grad_(False)
    views = load_images(args.images, args.device, args.height, args.width)
    with torch.no_grad(), Stream3RQuantizedCache(model, backend=args.backend) as cache:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=args.device.startswith("cuda")):
            predictions = infer_stream3r(model, views)
        audit = cache.audit(len(views))
    arrays = {
        key: torch.cat([row[key].detach().cpu() for row in predictions], dim=1).numpy()
        for key in predictions[0]
    }
    if not all(np.isfinite(value).all() for value in arrays.values()):
        raise ValueError("Nonfinite predictions")
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez(output, **arrays)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
