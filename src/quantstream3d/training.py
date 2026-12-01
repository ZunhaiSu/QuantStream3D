"""Clip-local QAD with the StreamVGGT distillation objective."""

import json
from pathlib import Path

import numpy as np
import torch
from torch import nn

from .runtime import QuantizedCache


def configure_trainable(model, scope="joint"):
    if scope not in ("joint", "heads", "blocks"):
        raise ValueError("scope must be joint, heads, or blocks")
    model.requires_grad_(False)
    modules = []
    if scope in ("joint", "heads"):
        modules += [model.camera_head, model.depth_head, model.point_head]
    if scope in ("joint", "blocks"):
        modules += [model.aggregator.frame_blocks, model.aggregator.global_blocks]
    for module in modules:
        module.requires_grad_(True)
    return [name for name, parameter in model.named_parameters() if parameter.requires_grad]


class StudentClip(nn.Module):
    def __init__(self, student, scope="joint"):
        super().__init__()
        self.student = student
        self.selected_names = configure_trainable(student, scope)
        self.adapter = QuantizedCache(student, mode="ste")

    def train(self, mode=True):
        super().train(mode)
        self.student.aggregator.patch_embed.eval()
        return self

    def forward(self, views):
        if len(views) < 2:
            raise ValueError("At least two chronological views required")
        self.adapter.reset()
        try:
            result = self.student.inference(views, query_points=None)
            self.adapter.audit(len(views))
            return result
        finally:
            # Releases ownership, not autograd edges held by returned predictions.
            self.adapter.reset()


def strict_finite(value, name="tensor"):
    if not isinstance(value, torch.Tensor) or not bool(torch.isfinite(value).all()):
        raise ValueError("Nonfinite " + name)
    return value


class DistillationLoss(nn.Module):
    def __init__(self):
        super().__init__()
        from ._upstream_loss import DistillLoss

        self.original = DistillLoss()

    def forward(self, teacher, student):
        if len(teacher) != len(student) or len(teacher) < 2:
            raise ValueError("Matching chronological teacher/student predictions required")
        keys = ("camera_pose", "depth", "depth_conf", "pts3d_in_other_view", "conf")
        for target, prediction in zip(teacher, student):
            for key in keys:
                a, b = target[key], prediction[key]
                strict_finite(a, key)
                strict_finite(b, key)
                if (
                    a.shape != b.shape
                    or a.device != b.device
                    or a.dtype != torch.float32
                    or b.dtype != torch.float32
                    or a.requires_grad
                ):
                    raise ValueError(
                        "Native FP32 heads and frozen matched teacher targets required"
                    )
            mask = target["valid_mask"]
            if (
                mask.dtype != torch.bool
                or mask.shape != target["depth"].shape[:-1]
                or not bool(mask.any())
            ):
                raise ValueError("Nonempty real per-view validity mask required")
            if any(key in target or key in prediction for key in ("track", "vis", "track_conf")):
                raise ValueError("This example has no tracking objective")
        loss, details = self.original(teacher, student)
        strict_finite(loss, "distillation loss")
        return loss, details


class ClipObjective(nn.Module):
    """One scalar across the whole clip, suitable for a single DDP boundary."""

    def __init__(self, student_clip):
        super().__init__()
        self.student_clip = student_clip
        self.criterion = DistillationLoss()

    def forward(self, views, teacher_rows):
        result = self.student_clip(views)
        with torch.autocast(views[0]["img"].device.type, enabled=False):
            loss, _ = self.criterion(teacher_rows, result.ress)
        return loss


class ClipDataset:
    """Manifest of preprocessed NPZ clips: images[S,3,H,W], valid_mask[S,H,W]."""

    def __init__(self, manifest, views=10):
        self.path = Path(manifest)
        self.files = json.loads(self.path.read_text(encoding="utf-8"))
        if (
            not isinstance(self.files, list)
            or not self.files
            or any(not isinstance(x, str) for x in self.files)
        ):
            raise ValueError("Manifest must be a nonempty JSON list of NPZ file paths")
        self.views = views

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        path = self.path.parent / self.files[index]
        with np.load(path, allow_pickle=False) as clip:
            images, mask = clip["images"].copy(), clip["valid_mask"].copy()
        if (
            images.dtype != np.float32
            or images.ndim != 4
            or images.shape[:2] != (self.views, 3)
            or mask.dtype != np.bool_
            or mask.shape != (self.views, *images.shape[-2:])
            or min(images.shape[-2:]) < 14
            or any(d % 14 for d in images.shape[-2:])
            or not np.isfinite(images).all()
            or images.min() < 0
            or images.max() > 1
            or not mask.reshape(self.views, -1).any(1).all()
        ):
            raise ValueError("Invalid clip: expected finite [0,1] RGB and nonempty valid masks")
        return [
            {
                "img": torch.from_numpy(im).unsqueeze(0),
                "valid_mask": torch.from_numpy(m).unsqueeze(0),
            }
            for im, m in zip(images, mask)
        ]


def build_optimizer(model, lr=1e-5):
    decay, no_decay = [], []
    for name, parameter in model.named_parameters():
        if parameter.requires_grad:
            (no_decay if parameter.ndim == 1 or name.endswith(".bias") else decay).append(parameter)
    if not decay and not no_decay:
        raise ValueError("No trainable parameters")
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": 0.05}, {"params": no_decay, "weight_decay": 0.0}],
        lr=lr,
        betas=(0.9, 0.95),
        foreach=False,
    )
