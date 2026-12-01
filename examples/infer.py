"""Chronological StreamVGGT quantized inference, with explicit local assets."""

import argparse
import json

import torch

from quantstream3d import QuantizedCache
from quantstream3d.upstream import load_images, load_model, save_predictions


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--output", default="outputs/predictions.npz")
    p.add_argument("--backend", choices=["torch", "triton"], default="torch")
    p.add_argument("--mode", choices=["packed", "unquantized_h"], default="packed")
    p.add_argument("--device", default="cuda")
    p.add_argument("--height", type=int, default=518)
    p.add_argument("--width", type=int, default=518)
    a = p.parse_args()
    model = load_model(a.upstream, a.checkpoint, a.device).requires_grad_(False)
    views = load_images(a.images, a.device, a.height, a.width)
    with torch.no_grad(), QuantizedCache(model, a.mode, a.backend) as cache:
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=a.device.startswith("cuda")):
            result = model.inference(views, query_points=None)
        audit = cache.audit(len(views))
        save_predictions(a.output, result)
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
