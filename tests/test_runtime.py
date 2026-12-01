"""Small architectural fixture, not a full StreamVGGT accuracy certificate."""

import pytest
import torch
from torch import nn

from quantstream3d.runtime import QuantizationPolicy, QuantizedCache


class IdentityRoPE(nn.Module):
    def forward(self, x, pos):
        return x


class Attention(nn.Module):
    def __init__(self):
        super().__init__()
        self.head_dim, self.num_heads, self.fused_attn = 64, 16, True
        self.qkv = nn.Linear(1024, 3072)
        self.q_norm, self.k_norm = nn.LayerNorm(64), nn.LayerNorm(64)
        self.rope = IdentityRoPE()
        self.attn_drop, self.proj_drop = nn.Dropout(0), nn.Dropout(0)
        self.proj = nn.Linear(1024, 1024)

    def forward(self, *args, **kwargs):
        raise RuntimeError("Native sentinel restored")


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()
        self.ffn = nn.Linear(1024, 1024)
        self.ffn_completed = False

    def forward(self, x, marker=None):
        y, marker = self.attn(x, past_key_values=marker, use_cache=True)
        z = y + self.ffn(y)
        self.ffn_completed = True
        return z, marker


class Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.aggregator = nn.Module()
        self.aggregator.global_blocks = nn.ModuleList([Block(), Block()])
        self.aggregator.patch_start_idx = 5


def run_frame(model, x, markers):
    out = []
    for block, marker in zip(model.aggregator.global_blocks, markers):
        x, marker = block(x, marker)
        out.append(marker)
    return x, out


@pytest.mark.parametrize("mode", ["packed", "ste", "unquantized_h"])
def test_clip_lifecycle_restore_and_gradient(mode):
    torch.manual_seed(1)
    model = Model().eval()
    originals = [b.attn.forward for b in model.aggregator.global_blocks]
    policy = QuantizationPolicy(layers=2, protected_layer=1)
    x = torch.randn(1, 7, 1024, requires_grad=mode == "ste")
    with torch.set_grad_enabled(mode == "ste"), QuantizedCache(model, mode, policy=policy) as cache:
        _, markers = run_frame(model, x, [None, None])
        assert all(b.ffn_completed for b in model.aggregator.global_blocks)
        y, markers = run_frame(model, torch.randn_like(x), markers)
        report = cache.audit(2)
        assert report["qkv_calls"] == [2, 2]
        if mode == "ste":
            y.square().mean().backward()
            assert torch.isfinite(x.grad).all() and torch.count_nonzero(x.grad) > 0
        if mode == "packed":
            assert report["GA_persistent_tensor_bytes"] > 0
        cache.reset()
        with pytest.raises(ValueError):
            run_frame(model, x, markers)
    assert all(b.attn.forward == fn for b, fn in zip(model.aggregator.global_blocks, originals))
    assert cache.restored and not cache.handles


def test_exception_restores_instance_methods():
    model = Model()
    original = model.aggregator.global_blocks[0].attn.forward
    with pytest.raises(RuntimeError):
        with QuantizedCache(model, policy=QuantizationPolicy(2, 1)):
            raise RuntimeError("injected application error")
    assert model.aggregator.global_blocks[0].attn.forward == original


def test_cuda_backend_rejects_cpu_before_patching(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    model = Model()
    original = model.aggregator.global_blocks[0].attn.forward
    with pytest.raises(RuntimeError, match="requires CUDA"):
        QuantizedCache(model, backend="triton", policy=QuantizationPolicy(2, 1))
    assert model.aggregator.global_blocks[0].attn.forward == original
