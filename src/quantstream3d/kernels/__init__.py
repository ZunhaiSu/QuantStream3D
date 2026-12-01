"""CUDA-only fast paths. Standard SDPA still computes attention.

The history kernel fuses decode and concatenation, and materializes temporary
floating K/V operands. It is not direct low-bit attention or quantized GEMM.
"""

import torch
import triton as tr

from ..quantization import AffineTensor, KVFrame, validate_pair
from ._ops import _encode_pair, _h64_pair, _history_cat_integer_batch


@torch.no_grad()
def hadamard_pair(q, k):
    validate_pair(q, k)
    if not q.is_cuda:
        raise ValueError("Triton requires CUDA")
    oq, ok = (
        torch.empty_like(q, memory_format=torch.contiguous_format),
        torch.empty_like(k, memory_format=torch.contiguous_format),
    )
    _h64_pair[(tr.cdiv(q.numel(), 1024), 2)](
        q,
        k,
        oq,
        ok,
        q.numel(),
        q.shape[1],
        q.shape[2],
        *q.stride(),
        *k.stride(),
        BLOCK=1024,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return oq, ok


@torch.no_grad()
def encode_frame(k, v, bits=2, grouping="KCVC"):
    validate_pair(k, v)
    if not k.is_cuda or type(bits) is not int or bits not in (2, 4) or grouping != "KCVC":
        raise ValueError("CUDA KCVC INT2/INT4 required")
    b, h, n, _ = k.shape
    groups = tr.cdiv(n, 64)
    flags = torch.empty((2, b * h, groups), dtype=torch.bool, device=k.device)
    sides = []
    for x in (k, v):
        shape = (b, h, groups, 64, 64)
        codes = torch.empty(
            b * h * groups * 64 * 64 // (8 // bits), dtype=torch.uint8, device=x.device
        )
        scale = torch.empty((b, h, groups, 1, 64), dtype=torch.float32, device=x.device)
        sides.append(AffineTensor(codes, scale, torch.empty_like(scale), shape, bits))
    ks, vs = sides
    _encode_pair[(b * h, groups, 2)](
        k,
        v,
        ks.codes,
        vs.codes,
        ks.scale,
        ks.zero,
        vs.scale,
        vs.zero,
        flags,
        n,
        b * h,
        h,
        *k.stride(),
        *v.stride(),
        bits,
        True,
        num_warps=4,
        enable_fp_fusion=False,
    )
    if not bool(flags.all()) or not all(
        bool(torch.isfinite(t).all()) for s in sides for t in (s.scale, s.zero)
    ):
        raise ValueError("Nonfinite input or affine metadata")
    return KVFrame(
        *sides,
        tuple(k.shape),
        (k.dtype, v.dtype),
        grouping,
        torch.tensor(bits, dtype=torch.uint8, device=k.device),
    )


@torch.no_grad()
def decode_history(previous, key, value):
    validate_pair(key, value)
    if not key.is_cuda or key.shape[1] != 16:
        raise ValueError("CUDA StreamVGGT H16 required")
    if not previous:
        return key, value
    table = []
    for frame in previous:
        if (
            frame.original_shape != tuple(key.shape)
            or frame.original_dtypes != (key.dtype, value.dtype)
            or frame.grouping != "KCVC"
        ):
            raise ValueError("History shape/dtype/grouping differs from the current frame")
        if frame.key.bits != frame.value.bits or frame.key.bits not in (2, 4):
            raise ValueError("Matching historical K/V bit widths required")
        tensors = [
            frame.key.codes,
            frame.value.codes,
            frame.key.scale,
            frame.key.zero,
            frame.value.scale,
            frame.value.zero,
        ]
        if any(t.device != key.device or not t.is_contiguous() for t in tensors):
            raise ValueError("Contiguous payload tensors on the current CUDA device required")
        table.append([t.data_ptr() for t in tensors] + [frame.key.bits])
    # Ephemeral pointer table: payload owners remain live throughout the launch.
    descriptors = torch.tensor(table, dtype=torch.int64, device=key.device)
    b, h, n, d = key.shape
    shape = (b, h, (len(previous) + 1) * n, d)
    outk = torch.empty(shape, dtype=key.dtype, device=key.device)
    outv = torch.empty(shape, dtype=value.dtype, device=value.device)
    _history_cat_integer_batch[(tr.cdiv(n * d, 1024), b * h, len(previous) + 1)](
        descriptors,
        key,
        value,
        outk,
        outv,
        len(previous),
        n,
        tr.cdiv(n, 64) * 64,
        *key.stride(),
        *value.stride(),
        BLOCK=1024,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return outk, outv
