import itertools

import pytest
import torch

from quantstream3d.quantization import (
    decode_frame,
    encode_frame,
    fake_quantize,
    hadamard64,
    pack_codes,
    unpack_codes,
)
from quantstream3d.runtime import QuantizationPolicy


@pytest.mark.parametrize("bits", [2, 4])
def test_unsigned_packing_exact_bytes(bits):
    codes = torch.arange(1 << bits, dtype=torch.uint8).repeat(3)[:-1]
    packed = pack_codes(codes, bits)
    flat = codes.tolist()
    expected = [
        sum(v << (j * bits) for j, v in enumerate(flat[i : i + 8 // bits]))
        for i in range(0, len(flat), 8 // bits)
    ]
    assert packed.tolist() == expected
    assert torch.equal(unpack_codes(packed, codes.shape, bits), codes)
    with pytest.raises(ValueError):
        unpack_codes(packed[:-1], codes.shape, bits)


@pytest.mark.parametrize(
    "dtype,bits,grouping,tokens",
    itertools.product([torch.float32, torch.bfloat16], [2, 4], ["KCVC", "KTVT"], [17, 65, 195]),
)
def test_reference_rounding_padding_dtype_and_ste(dtype, bits, grouping, tokens):
    torch.manual_seed(3)
    x = torch.randn(1, 2, tokens, 64, dtype=dtype)
    x[:, :, :3] = 0.0  # include exact zero groups on the per-token axis
    before, rng = x.clone(), torch.random.get_rng_state().clone()
    p = encode_frame(x, x, bits, grouping)
    actual, _ = decode_frame(p)
    assert actual.shape == x.shape and actual.dtype == x.dtype
    assert torch.equal(actual, fake_quantize(x, bits, grouping))
    # Independent group loop, not the packed decoder, establishes QDQ values.
    expected = torch.empty_like(x)
    levels = (1 << bits) - 1
    for b in range(x.shape[0]):
        for h in range(x.shape[1]):
            for start in range(0, tokens, 64 if grouping == "KCVC" else 1):
                end = min(start + (64 if grouping == "KCVC" else 1), tokens)
                block = x[b, h, start:end].float()
                axis = 0 if grouping == "KCVC" else 1
                lo, hi = block.amin(axis, keepdim=True), block.amax(axis, keepdim=True)
                delta = (hi - lo) / levels
                safe = torch.where(delta > 0, delta, 1.0)
                zero = torch.round(-lo / safe)
                q = torch.clamp(torch.round(block / safe) + zero, 0, levels)
                reconstructed = torch.where(delta > 0, safe * (q - zero), lo)
                expected[b, h, start:end] = reconstructed.to(dtype)
    assert torch.equal(actual, expected)
    assert torch.equal(before, x) and torch.equal(rng, torch.random.get_rng_state())
    assert all(
        t.untyped_storage().data_ptr() != x.untyped_storage().data_ptr()
        for t in p.tensors().values()
    )
    assert p.storage_bytes() == sum(t.numel() * t.element_size() for t in p.tensors().values())


def test_ste_history_gradient_and_constant_groups():
    x = torch.full((1, 2, 65, 64), 2.5, requires_grad=True)
    y = fake_quantize(x)
    assert torch.equal(y, x)
    weight = torch.randn_like(y)
    (y * weight).sum().backward()
    assert torch.equal(x.grad, weight)
    p = encode_frame(x.detach(), x.detach())
    assert torch.equal(decode_frame(p)[0], x)


def test_hadamard_explicit_matrix_and_inverse():
    x = torch.randn(2, 3, 17, 64)
    matrix = torch.tensor(
        [[(-1 if (i & j).bit_count() % 2 else 1) / 8 for j in range(64)] for i in range(64)]
    )
    torch.testing.assert_close(hadamard64(x), x @ matrix, atol=2e-6, rtol=1e-5)
    torch.testing.assert_close(hadamard64(hadamard64(x)), x, atol=2e-6, rtol=1e-5)


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -float("inf")])
def test_nonfinite_inputs_rejected(bad):
    x = torch.ones(1, 2, 65, 64)
    x.flatten()[0] = bad
    with pytest.raises(ValueError):
        encode_frame(x, x)
    with pytest.raises(ValueError):
        fake_quantize(x)


def test_fixed_policy_and_mixed_dtypes():
    p = QuantizationPolicy()
    for layer in range(24):
        for frame in range(4):
            assert p.bits(layer, frame) == (4 if frame == 0 or layer == 14 else 2)
    x = torch.randn(1, 2, 65, 64)
    k, v = decode_frame(encode_frame(x, x.bfloat16()))
    assert k.dtype == torch.float32 and v.dtype == torch.bfloat16
    for bits in [0, 3, 8, True]:
        with pytest.raises(ValueError):
            encode_frame(x, x, bits)
