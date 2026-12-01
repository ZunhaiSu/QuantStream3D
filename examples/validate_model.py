"""Full-checkpoint functional check: packed parity, reset, and one QAD step.

Uses two synthetic RGB frames; this is not a benchmark or training experiment.
No checkpoint is saved or overwritten. Reports are written only when requested.
"""

import argparse
import json
from pathlib import Path

import torch

from quantstream3d import QuantizedCache
from quantstream3d.training import ClipObjective, StudentClip, build_optimizer
from quantstream3d.upstream import load_model

KEYS = ("camera_pose", "depth", "depth_conf", "pts3d_in_other_view", "conf")


def snapshot(rows):
    out = []
    for row in rows:
        values = {}
        for key in KEYS:
            value = row[key].detach().cpu().contiguous().clone()
            if not bool(torch.isfinite(value).all()):
                raise ValueError("Nonfinite model prediction: " + key)
            values[key] = value
        out.append(values)
    return out


def exact(a, b):
    return len(a) == len(b) and all(
        a[i][key].dtype == b[i][key].dtype
        and a[i][key].shape == b[i][key].shape
        and torch.equal(a[i][key].view(torch.uint8), b[i][key].view(torch.uint8))
        for i in range(len(a))
        for key in KEYS
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--size", type=int, default=56)
    p.add_argument("--skip-training", action="store_true")
    p.add_argument("--report", help="Optional runtime JSON path, e.g. outputs/validation.json")
    a = p.parse_args()
    if not torch.cuda.is_available() or a.size < 28 or a.size % 14:
        p.error("CUDA and a patch-aligned image size >=28 required")
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    model = load_model(a.upstream, a.checkpoint).requires_grad_(False)
    views = [
        {
            "img": torch.rand(1, 3, a.size, a.size, device="cuda"),
            "valid_mask": torch.ones(1, a.size, a.size, dtype=torch.bool, device="cuda"),
        }
        for _ in range(2)
    ]
    report = {
        "synthetic_frames": 2,
        "image_size": a.size,
        "benchmark": False,
        "checkpoint_written": False,
        "pruning": False,
    }
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        teacher_rows = model.inference(views, query_points=None).ress
        snapshot(teacher_rows)
        with QuantizedCache(model, "packed", "torch") as cache:
            slow = snapshot(model.inference(views, query_points=None).ress)
            report["torch_cache"] = cache.audit(2)
        with QuantizedCache(model, "packed", "triton") as cache:
            fast = snapshot(model.inference(views, query_points=None).ress)
            report["triton_cache"] = cache.audit(2)
            if not exact(slow, fast):
                raise ValueError("Full-model Torch/Triton five-head raw-byte mismatch")
            cache.reset()
            repeat = snapshot(model.inference(views, query_points=None).ress)
            cache.audit(2)
            if not exact(fast, repeat):
                raise ValueError("Cache reset changed full-model predictions")
    report["five_heads_Torch_Triton_rawbyte_equal"] = True
    report["reset_rawbyte_equal"] = True
    if not a.skip_training:
        clip = StudentClip(model, "joint").train()
        objective = ClipObjective(clip).cuda()
        optimizer = build_optimizer(model)
        try:
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = objective(views, teacher_rows)
            loss.backward()
            selected = [x for x in model.parameters() if x.requires_grad]
            if not all(x.grad is None or bool(torch.isfinite(x.grad).all()) for x in selected):
                raise ValueError("Nonfinite training gradients")
            changed = next(
                (x for x in selected if x.grad is not None and bool(torch.count_nonzero(x.grad))),
                None,
            )
            if changed is None:
                raise ValueError("No connected nonzero training gradient")
            before = changed.detach().clone()
            torch.nn.utils.clip_grad_norm_(selected, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if torch.equal(before, changed):
                raise ValueError("Optimizer step did not update a selected parameter")
            if any(x.grad is not None for x in model.aggregator.patch_embed.parameters()):
                raise ValueError("Frozen encoder acquired gradients")
            if any(clip.adapter.history):
                raise ValueError("Training cache survived the clip boundary")
            report["QAD_single_step"] = {
                "loss": float(loss.detach()),
                "finite_gradients": True,
                "parameter_updated": True,
                "frozen_encoder": True,
                "clip_cache_empty": True,
                "training_storage_packed": False,
            }
        finally:
            clip.adapter.restore()
    torch.cuda.synchronize()
    report["PASS"] = True
    text = json.dumps(report, indent=2, allow_nan=False)
    if a.report:
        path = Path(a.report)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text + "\n")
    print(text)


if __name__ == "__main__":
    main()
