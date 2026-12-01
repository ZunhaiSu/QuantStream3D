"""Instance-local StreamVGGT cache adapter. Original blocks and heads stay intact."""

import math
from dataclasses import dataclass

import torch
from torch.nn import functional as F

from .quantization import decode_frame, encode_frame, fake_quantize, hadamard64


@dataclass(frozen=True)
class QuantizationPolicy:
    layers: int = 24
    protected_layer: int = 14
    grouping: str = "KCVC"

    def __post_init__(self):
        if (
            self.layers < 1
            or not 0 <= self.protected_layer < self.layers
            or self.grouping not in ("KCVC", "KTVT")
        ):
            raise ValueError("Invalid layer count, protected layer, or grouping")

    def bits(self, layer, frame):
        if not 0 <= layer < self.layers or frame < 0:
            raise ValueError("Invalid zero-based layer/frame")
        return 4 if frame == 0 or layer == self.protected_layer else 2


@dataclass(frozen=True)
class CacheMarker:
    shape: tuple
    epoch: int
    layer: int


class QuantizedCache:
    """Modes: packed inference, differentiable STE, or matched unquantized H.

    Current K/V remain native for their own attention. History is committed by
    a post-block hook, after the original FFN. No global monkey patch is used.
    """

    def __init__(self, model, mode="packed", backend="torch", policy=None):
        self.policy = policy or QuantizationPolicy()
        if mode not in ("packed", "ste", "unquantized_h") or backend not in ("torch", "triton"):
            raise ValueError("Unsupported cache mode or backend")
        if backend == "triton" and (mode != "packed" or self.policy.grouping != "KCVC"):
            raise ValueError("Triton path supports packed KCVC inference only")
        if backend == "triton" and not torch.cuda.is_available():
            raise RuntimeError(
                "The Triton backend requires CUDA. Use backend='torch' for the CPU reference."
            )
        self.mode, self.backend = mode, backend
        self.blocks = model.aggregator.global_blocks
        if len(self.blocks) != self.policy.layers or model.aggregator.patch_start_idx != 5:
            raise ValueError("Expected StreamVGGT global blocks and five special tokens")
        for block in self.blocks:
            a = block.attn
            if (
                a.head_dim != 64
                or a.num_heads != 16
                or a.attn_drop.p != 0
                or a.proj_drop.p != 0
                or not a.fused_attn
            ):
                raise ValueError("H16/D64, zero dropout, native SDPA required")
        self.original = [b.attn.forward for b in self.blocks]
        self.handles, self.restored, self.epoch = [], False, 0
        self.reset()
        try:
            for layer, block in enumerate(self.blocks):
                block.attn.forward = self._attention(layer, block.attn)
                self.handles.append(block.register_forward_hook(self._commit(layer)))
        except Exception:
            self.restore()
            raise

    def reset(self):
        self.epoch += 1
        self.history = [[] for _ in self.blocks]
        self.pending = [None for _ in self.blocks]
        self.calls = [0 for _ in self.blocks]
        self.tokens = None

    def restore(self):
        if not self.restored:
            for block, original in zip(self.blocks, self.original):
                block.attn.forward = original
            for handle in self.handles:
                handle.remove()
            self.handles.clear()
            self.restored = True
            self.reset()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.restore()

    def _attention(self, layer, module):
        def forward(x, pos=None, attn_mask=None, past_key_values=None, use_cache=False):
            if (
                self.restored
                or not use_cache
                or attn_mask is not None
                or self.pending[layer] is not None
            ):
                raise ValueError(
                    "Reset clip, native causal-cache path, and no external mask required"
                )
            if self.mode != "ste" and torch.is_grad_enabled():
                raise ValueError("Packed/reference inference requires torch.no_grad()")
            frame = len(self.history[layer])
            if frame:
                if not isinstance(past_key_values, (tuple, list)) or len(past_key_values) != 2:
                    raise ValueError("Missing historical marker")
                if any(
                    not isinstance(m, CacheMarker)
                    or m.epoch != self.epoch
                    or m.layer != layer
                    or m.shape[2] != frame
                    for m in past_key_values
                ):
                    raise ValueError("Stale cache marker: reset before every clip")
            elif past_key_values is not None:
                raise ValueError("A fresh clip must have an empty native cache")
            b, t, c = x.shape
            if b < 1 or t <= 5 or c != 1024 or (self.tokens is not None and t != self.tokens):
                raise ValueError("Fixed within-clip token shape [B,T>5,1024] required")
            self.tokens = t
            q, k, v = module.qkv(x).reshape(b, t, 3, 16, 64).permute(2, 0, 3, 1, 4).unbind(0)
            q, k = module.q_norm(q), module.k_norm(k)
            if module.rope is None:
                raise ValueError("Native RoPE must run before Q/K rotation")
            q, k = module.rope(q, pos), module.rope(k, pos)
            if self.backend == "triton":
                from .kernels import decode_history, hadamard_pair

                q, k = hadamard_pair(q, k)
                kh, vh = decode_history(self.history[layer], k, v)
            else:
                q, k = hadamard64(q), hadamard64(k)
                previous = self.history[layer]
                pairs = [decode_frame(p) for p in previous] if self.mode == "packed" else previous
                kh = torch.cat([p[0] for p in pairs] + [k], 2) if pairs else k
                vh = torch.cat([p[1] for p in pairs] + [v], 2) if pairs else v
            z = F.scaled_dot_product_attention(q, kh, vh, dropout_p=0.0, is_causal=False)
            self.pending[layer] = (k, v, frame)
            self.calls[layer] += 1
            marker = CacheMarker((b, 16, frame + 1, t, 64), self.epoch, layer)
            return module.proj_drop(module.proj(z.transpose(1, 2).reshape(x.shape))), (
                marker,
                marker,
            )

        return forward

    def _commit(self, layer):
        def commit(module, inputs, output):
            if self.pending[layer] is None or not isinstance(output, tuple):
                raise ValueError("One original global block must finish before cache publication")
            k, v, frame = self.pending[layer]
            bits = self.policy.bits(layer, frame)
            if self.mode == "packed":
                if self.backend == "triton":
                    from .kernels import encode_frame as encode
                else:
                    encode = encode_frame
                stored = encode(k, v, bits, self.policy.grouping)
            elif self.mode == "ste":
                stored = tuple(fake_quantize(x, bits, self.policy.grouping) for x in (k, v))
            else:
                stored = (k, v)
            self.history[layer].append(stored)
            self.pending[layer] = None

        return commit

    def audit(self, frames):
        if self.calls != [frames] * len(self.blocks) or any(x is not None for x in self.pending):
            raise ValueError("Incomplete clip or uncommitted frame")
        report = {
            "frames": frames,
            "layers": len(self.blocks),
            "qkv_calls": list(self.calls),
            "mode": self.mode,
            "backend": self.backend,
            "grouping": self.policy.grouping,
            "QK_post_norm_RoPE_H64": True,
            "V_rotated": False,
            "ordinary_bits": 2,
            "first_frame_bits": 4,
            "protected_layer_zero_based": self.policy.protected_layer,
            "all_tokens_quantized": True,
            "training_storage_is_packed": False,
        }
        if self.mode == "packed":
            size = sum(p.storage_bytes() for h in self.history for p in h)
            logical = sum(2 * math.prod(p.original_shape) for h in self.history for p in h)
            report.update(
                GA_persistent_tensor_bytes=size,
                GA_logical_KV_scalars=logical,
                GA_storage_bits_per_scalar=8 * size / logical,
                includes_codes_FP32_scale_zero_padding_precision_marker=True,
                camera_head_cache_and_allocator_overhead_excluded=True,
            )
        return report
