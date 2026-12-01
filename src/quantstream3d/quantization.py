"""GS64 affine RTN, real INT2/INT4 packing, and identity STE.

KCVC groups 64 adjacent tokens independently for each head/channel, inside one
original frame. KTVT groups 64 channels per token. All tokens are included.
"""

import math
from dataclasses import dataclass

import torch

DTYPES = (torch.float32, torch.bfloat16, torch.float16)


def validate_pair(k, v):
    if (
        not isinstance(k, torch.Tensor)
        or not isinstance(v, torch.Tensor)
        or k.ndim != 4
        or k.shape != v.shape
        or min(k.shape) < 1
        or k.shape[-1] != 64
        or k.device != v.device
        or k.dtype not in DTYPES
        or v.dtype not in DTYPES
    ):
        raise ValueError("Matching nonempty [B,H,T,64] floating K/V required")
    if not bool(torch.isfinite(k).all() & torch.isfinite(v).all()):
        raise ValueError("Nonfinite K/V; inputs are never sanitized")


def group_tensor(x, grouping):
    if grouping == "KTVT":
        return x.float(), -1
    if grouping != "KCVC":
        raise ValueError("grouping must be KCVC or KTVT")
    y = x.float()
    padding = (-x.shape[2]) % 64
    if padding:
        y = torch.cat((y, y[:, :, -1:].expand(-1, -1, padding, -1)), 2)
    return y.reshape(x.shape[0], x.shape[1], -1, 64, 64), -2


def affine_codes(x, bits, axis):
    if type(bits) is not int or bits not in (2, 4):
        raise ValueError("Only integer bit widths 2 and 4 are supported")
    lo, hi = x.amin(axis, keepdim=True), x.amax(axis, keepdim=True)
    delta = (hi - lo) / ((1 << bits) - 1)
    variable = delta > 0
    scale = torch.where(variable, delta, torch.ones_like(delta))
    zero = (-lo / scale).round()
    # Two separate nearest-even round operations are intentional.
    codes = (x / scale).round().add(zero).clamp(0, (1 << bits) - 1)
    codes = torch.where(variable, codes, torch.zeros_like(codes)).to(torch.uint8)
    zero = torch.where(variable, zero, -lo)
    return codes, scale.contiguous(), zero.contiguous()


def pack_codes(codes, bits):
    if type(bits) is not int or bits not in (2, 4):
        raise ValueError("INT2/INT4 required")
    if codes.dtype != torch.uint8 or bool((codes >= (1 << bits)).any()):
        raise ValueError("Unsigned codes outside the declared range")
    values = codes.reshape(-1)
    per_byte = 8 // bits
    padding = (-values.numel()) % per_byte
    if padding:
        values = torch.cat((values, values.new_zeros(padding)))
    shifts = torch.arange(per_byte, device=codes.device, dtype=torch.uint8) * bits
    return (values.reshape(-1, per_byte) << shifts).sum(-1).to(torch.uint8)


def unpack_codes(payload, shape, bits):
    if type(bits) is not int or bits not in (2, 4):
        raise ValueError("INT2/INT4 required")
    count = math.prod(shape)
    per_byte = 8 // bits
    if (
        payload.ndim != 1
        or payload.dtype != torch.uint8
        or payload.numel() != (count + per_byte - 1) // per_byte
    ):
        raise ValueError("Packed byte length does not match shape and bit width")
    shifts = torch.arange(per_byte, device=payload.device, dtype=torch.uint8) * bits
    return ((payload[:, None] >> shifts) & ((1 << bits) - 1)).flatten()[:count].reshape(shape)


@dataclass
class AffineTensor:
    codes: torch.Tensor
    scale: torch.Tensor
    zero: torch.Tensor
    shape: tuple
    bits: int

    def decode(self):
        return self.scale * (unpack_codes(self.codes, self.shape, self.bits).float() - self.zero)


@dataclass
class KVFrame:
    key: AffineTensor
    value: AffineTensor
    original_shape: tuple
    original_dtypes: tuple
    grouping: str
    precision_marker: torch.Tensor

    def tensors(self):
        return {
            "k_codes": self.key.codes,
            "v_codes": self.value.codes,
            "k_scale": self.key.scale,
            "k_zero": self.key.zero,
            "v_scale": self.value.scale,
            "v_zero": self.value.zero,
            "precision_marker": self.precision_marker,
        }

    def storage_bytes(self):
        """Actual tensor backing bytes, including padding and precision marker."""
        unique = {}
        for tensor in self.tensors().values():
            storage = tensor.untyped_storage()
            unique[(str(tensor.device), storage.data_ptr())] = storage.nbytes()
        return sum(unique.values())


@torch.no_grad()
def encode_frame(k, v, bits=2, grouping="KCVC"):
    validate_pair(k, v)
    sides = []
    for x in (k, v):
        y, axis = group_tensor(x, grouping)
        codes, scale, zero = affine_codes(y, bits, axis)
        if not bool(torch.isfinite(scale).all() & torch.isfinite(zero).all()):
            raise ValueError("Nonfinite affine metadata")
        sides.append(AffineTensor(pack_codes(codes, bits), scale, zero, tuple(y.shape), bits))
    return KVFrame(
        *sides,
        tuple(k.shape),
        (k.dtype, v.dtype),
        grouping,
        torch.tensor(bits, dtype=torch.uint8, device=k.device),
    )


def decode_frame(frame):
    pair = []
    for side, dtype in zip((frame.key, frame.value), frame.original_dtypes):
        y = side.decode()
        if frame.grouping == "KCVC":
            y = y.flatten(2, 3)[:, :, : frame.original_shape[2]]
        pair.append(y.to(dtype))
    return tuple(pair)


class _AffineSTE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, bits, grouping):
        y, axis = group_tensor(x, grouping)
        codes, scale, zero = affine_codes(y, bits, axis)
        decoded = scale * (codes.float() - zero)
        if grouping == "KCVC":
            decoded = decoded.flatten(2, 3)[:, :, : x.shape[2]]
        if not bool(torch.isfinite(decoded).all()):
            raise ValueError("Nonfinite QDQ result")
        return decoded.to(x.dtype)

    @staticmethod
    def backward(ctx, gradient):
        return gradient, None, None


def fake_quantize(x, bits=2, grouping="KCVC"):
    """Identity STE: differentiable native storage, not a packed inference cache."""
    validate_pair(x, x)
    return _AffineSTE.apply(x, bits, grouping)


def hadamard64(x):
    """Normalized six-stage Sylvester transform; FP32 arithmetic, native output."""
    if x.shape[-1] != 64 or x.dtype not in DTYPES:
        raise ValueError("Floating D64 operand required")
    y = x.float()
    size = 1
    while size < 64:
        a, b = y.reshape(*y.shape[:-1], -1, 2, size).unbind(-2)
        y = torch.stack((a + b, a - b), -2).reshape(x.shape)
        size *= 2
    return (y / 8).to(x.dtype)
