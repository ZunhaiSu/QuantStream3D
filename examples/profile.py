"""Measure a complete request after input/model loading, with optional trace."""

import argparse
import json
import statistics
import time
from contextlib import nullcontext
from pathlib import Path

import torch

from quantstream3d import QuantizedCache
from quantstream3d.upstream import load_images, load_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--images", required=True)
    p.add_argument("--mode", choices=["native", "unquantized_h", "packed"], default="packed")
    p.add_argument("--backend", choices=["torch", "triton"], default="torch")
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--height", type=int, default=518)
    p.add_argument("--width", type=int, default=518)
    p.add_argument("--output", default="outputs/profile.json")
    p.add_argument(
        "--trace", help="Optional Chrome trace path; keep outside the submitted code package"
    )
    a = p.parse_args()
    if not torch.cuda.is_available() or a.repeats < 1 or a.warmup < 0:
        p.error("CUDA, repeats>=1 and warmup>=0 required")
    if a.mode != "packed" and a.backend != "torch":
        p.error("Use the torch backend for native/unquantized references")
    model = load_model(a.upstream, a.checkpoint).requires_grad_(False)
    views = load_images(a.images, height=a.height, width=a.width)
    adapter = QuantizedCache(model, a.mode, a.backend) if a.mode != "native" else nullcontext(None)
    rows = []
    with torch.no_grad(), adapter as cache:

        def request():
            if cache is not None:
                cache.reset()
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model.inference(views, query_points=None)
            return result

        for _ in range(a.warmup):
            result = request()
            del result
        if cache is not None:
            cache.reset()
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        for _ in range(a.repeats):
            if cache is not None:
                cache.reset()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            begin = time.perf_counter()
            result = request()
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - begin
            rows.append(
                {
                    "seconds": elapsed,
                    "frames_per_second": len(views) / elapsed,
                    "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                    "peak_allocated_above_loaded_model_inputs_bytes": torch.cuda.max_memory_allocated()
                    - base,
                }
            )
            del result
        audit = cache.audit(len(views)) if cache is not None else None
        if a.trace:
            trace = Path(a.trace)
            trace.parent.mkdir(parents=True, exist_ok=True)
            with torch.profiler.profile(
                activities=[
                    torch.profiler.ProfilerActivity.CPU,
                    torch.profiler.ProfilerActivity.CUDA,
                ],
                record_shapes=True,
                profile_memory=True,
            ) as profiler:
                result = request()
                torch.cuda.synchronize()
                del result
            profiler.export_chrome_trace(str(trace))
    report = {
        "mode": a.mode,
        "backend": a.backend,
        "frames": len(views),
        "warmup": a.warmup,
        "runs": rows,
        "median_seconds": statistics.median(r["seconds"] for r in rows),
        "loaded_model_inputs_allocated_bytes": base,
        "cache_audit": audit,
        "timing_scope": "complete inference after image preprocessing and checkpoint loading; includes all heads",
        "trace_excluded_from_timing": True,
    }
    target = Path(a.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
