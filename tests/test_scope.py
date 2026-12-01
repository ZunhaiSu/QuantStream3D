import torch
from torch import nn

from quantstream3d.training import build_optimizer, configure_trainable


def fixture():
    model = nn.Module()
    model.aggregator = nn.Module()
    model.aggregator.frame_blocks = nn.ModuleList([nn.Linear(4, 4)])
    model.aggregator.global_blocks = nn.ModuleList([nn.Linear(4, 4)])
    model.aggregator.patch_embed = nn.Linear(4, 4)
    model.aggregator.camera_token = nn.Parameter(torch.randn(1, 4))
    model.aggregator.register_token = nn.Parameter(torch.randn(4, 4))
    model.camera_head, model.depth_head, model.point_head = (nn.Linear(4, 4) for _ in range(3))
    model.track_head = nn.Linear(4, 4)
    return model


def test_scope_freezing_and_optimizer_coverage():
    for scope in ("joint", "heads", "blocks"):
        model = fixture()
        selected = configure_trainable(model, scope)
        assert selected and not any(
            "patch_embed" in n or "token" in n or "track_head" in n for n in selected
        )
        assert any("global_blocks" in n for n in selected) == (scope != "heads")
        assert any("camera_head" in n for n in selected) == (scope != "blocks")
        optimizer = build_optimizer(model)
        ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
        assert len(ids) == len(set(ids))
        assert set(ids) == {id(p) for p in model.parameters() if p.requires_grad}
        for group in optimizer.param_groups:
            for parameter in group["params"]:
                name = next(n for n, p in model.named_parameters() if p is parameter)
                assert group["weight_decay"] == (
                    0 if parameter.ndim == 1 or name.endswith(".bias") else 0.05
                )
