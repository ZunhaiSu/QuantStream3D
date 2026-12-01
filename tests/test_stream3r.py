import pytest
import torch
from test_runtime import Attention, Model
from torch import nn

from quantstream3d.runtime import QuantizationPolicy
from quantstream3d.stream3r import Stream3RQuantizedCache


class Stream3RBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = Attention()
        self.ffn = nn.Linear(1024, 1024)

    def forward(self, x, cache):
        y, cache = self.attn(x, kv_cache=cache)
        return y + self.ffn(y), cache


def test_stream3r_cache_bridge_reset_and_restore():
    model = Model().eval()
    model.aggregator.global_blocks = nn.ModuleList([Stream3RBlock(), Stream3RBlock()])
    original = model.aggregator.global_blocks[0].attn.forward
    with torch.no_grad(), Stream3RQuantizedCache(model, policy=QuantizationPolicy(2, 1)) as adapter:
        caches = [[None, None], [None, None]]
        for _ in range(3):
            x = torch.randn(1, 7, 1024)
            for i, block in enumerate(model.aggregator.global_blocks):
                x, caches[i] = block(x, caches[i])
        assert torch.isfinite(x).all()
        assert adapter.audit(3)["qkv_calls"] == [3, 3]
        adapter.reset()
        with pytest.raises(ValueError, match="fresh clip"):
            model.aggregator.global_blocks[0](x, caches[0])
    assert model.aggregator.global_blocks[0].attn.forward == original


def test_stream3r_training_is_not_silently_enabled():
    with pytest.raises(ValueError, match="inference only"):
        Stream3RQuantizedCache(Model(), mode="ste")
