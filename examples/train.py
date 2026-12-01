"""Clip-level QAD example. Supports one GPU or torchrun DDP; no hidden resume."""

import argparse
import math
import os
from pathlib import Path

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel

from quantstream3d.training import ClipDataset, ClipObjective, StudentClip, build_optimizer
from quantstream3d.upstream import load_model


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", required=True)
    p.add_argument(
        "--checkpoint", required=True, help="Original FP initialization for teacher and student"
    )
    p.add_argument("--manifest", required=True)
    p.add_argument("--output", default="outputs/qad")
    p.add_argument("--scope", choices=["joint", "heads", "blocks"], default="joint")
    p.add_argument("--steps", type=int, default=2000)
    p.add_argument("--schedule-horizon", type=int, default=23718)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--views", type=int, default=10)
    a = p.parse_args()
    if (
        not 1 <= a.steps <= a.schedule_horizon
        or a.schedule_horizon <= 100
        or a.save_every < 1
        or a.views < 2
    ):
        p.error("Require positive steps/save interval, horizon>100 and at least two views")
    if not torch.cuda.is_available():
        raise RuntimeError("Full-model QAD requires CUDA; run unit tests for CPU primitives")
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank, local_rank = int(os.environ.get("RANK", "0")), int(os.environ.get("LOCAL_RANK", "0"))
    torch.cuda.set_device(local_rank)
    if world > 1:
        dist.init_process_group("nccl")
    torch.manual_seed(0)
    teacher = load_model(a.upstream, a.checkpoint).requires_grad_(False)
    student = load_model(a.upstream, a.checkpoint)
    clip = StudentClip(student, a.scope).train()
    objective = ClipObjective(clip).cuda()
    optimizer = build_optimizer(student)
    if world > 1:
        objective = DistributedDataParallel(
            objective, device_ids=[local_rank], broadcast_buffers=False
        )
    dataset = ClipDataset(a.manifest, a.views)
    output = Path(a.output)
    output_error = [None]
    if rank == 0:
        try:
            output.mkdir(parents=True, exist_ok=False)
        except OSError as error:
            output_error[0] = str(error)
    if world > 1:
        dist.broadcast_object_list(output_error, src=0)
    if output_error[0] is not None:
        if world > 1:
            dist.destroy_process_group()
        raise RuntimeError(
            "Cannot create the training output directory; choose a new --output path. "
            + output_error[0]
        )
    try:
        for step in range(a.steps):
            views = [
                {k: v.cuda() for k, v in row.items()}
                for row in dataset[(step * world + rank) % len(dataset)]
            ]
            clock = step + 1
            lr = (
                1e-5 * clock / 100
                if clock < 100
                else 1e-7
                + (1e-5 - 1e-7)
                * 0.5
                * (1 + math.cos(math.pi * (clock - 100) / (a.schedule_horizon - 100)))
            )
            for group in optimizer.param_groups:
                group["lr"] = lr
            optimizer.zero_grad(set_to_none=True)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                target = teacher.inference(views, query_points=None).ress
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = objective(views, target)
            # DDP already averages rank gradients; never divide the loss by world.
            loss.backward()
            selected = [x for x in student.parameters() if x.requires_grad]
            if not all(x.grad is None or bool(torch.isfinite(x.grad).all()) for x in selected):
                raise ValueError("Nonfinite gradients; refusing optimizer update")
            torch.nn.utils.clip_grad_norm_(selected, 1.0, error_if_nonfinite=True)
            optimizer.step()
            if rank == 0 and (clock % 10 == 0 or clock == 1):
                print(f"step={clock} loss={loss.item():.6f} lr={lr:.8g}", flush=True)
            if rank == 0 and (clock % a.save_every == 0 or clock == a.steps):
                torch.save(
                    {
                        "model": student.state_dict(),
                        "completed_updates": clock,
                        "scope": a.scope,
                        "policy": "KCVC-GS64-K2V2-First4-GA14_4-QK_H64",
                        "schedule_horizon": a.schedule_horizon,
                    },
                    output / f"step_{clock:06d}.pt",
                )
    finally:
        clip.adapter.restore()
        if world > 1:
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
