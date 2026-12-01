"""STream3R causal inference using the shared QuantStream3D packed-cache policy."""

import sys
from pathlib import Path

import torch

from .checkpoints import load_state
from .runtime import QuantizedCache


class Stream3RQuantizedCache(QuantizedCache):
    """Bridge the upstream kv_cache argument to the shared cache implementation."""

    def __init__(self, model, mode="packed", backend="torch", policy=None):
        if mode == "ste":
            raise ValueError("This STream3R entry point supports inference only")
        super().__init__(model, mode, backend, policy)

    def _attention(self, layer, module):
        attention = super()._attention(layer, module)

        def forward(x, pos=None, attn_mask=None, kv_cache=None):
            if kv_cache is None or len(kv_cache) != 2:
                raise ValueError("STream3R requires a causal KV cache for each global block")
            if kv_cache[0] is None and kv_cache[1] is None:
                past = None
            else:
                past = kv_cache
            return attention(x, pos, attn_mask, past_key_values=past, use_cache=True)

        return forward


def load_stream3r(upstream, checkpoint, device="cuda"):
    root = Path(upstream).expanduser().resolve()
    if not (root / "stream3r/models/stream3r.py").is_file():
        raise ValueError("--upstream must point to a STream3R checkout")
    sys.path.insert(0, str(root))
    from stream3r.models.stream3r import STream3R

    model = STream3R()
    model.load_state_dict(load_state(checkpoint), strict=True)
    return model.to(device).eval()


def infer_stream3r(model, views):
    """Process one chronological frame per call, preserving the native camera cache."""
    if not views:
        raise ValueError("At least one image is required")
    if torch.is_grad_enabled() or model.training:
        raise ValueError("STream3R inference requires eval mode and torch.no_grad()")
    global_cache = [[None, None] for _ in model.aggregator.global_blocks]
    camera_cache = [[[None, None] for _ in model.camera_head.trunk] for _ in range(4)]
    result = []
    fields = ("pose_enc", "depth", "depth_conf", "world_points", "world_points_conf")
    for view in views:
        prediction = model(
            view["img"].unsqueeze(1),
            mode="causal",
            aggregator_kv_cache_list=global_cache,
            camera_head_kv_cache_list=camera_cache,
        )
        global_cache = prediction["aggregator_kv_cache_list"]
        camera_cache = prediction["camera_head_kv_cache_list"]
        result.append({key: prediction[key] for key in fields})
    return result
