"""CUDA parity example: reference payload bytes, fused decode/cat, H64 pair."""

import argparse

import torch

from quantstream3d.quantization import decode_frame, encode_frame, hadamard64


def same_bytes(a, b):
    return (
        a.dtype == b.dtype
        and a.shape == b.shape
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--tokens", type=int, default=1004)
    a = p.parse_args()
    if not torch.cuda.is_available() or a.tokens < 1:
        p.error("CUDA and positive token count required")
    from quantstream3d import kernels

    torch.manual_seed(0)
    k = torch.randn(1, 16, a.tokens, 64, device="cuda", dtype=torch.float32)
    v = torch.randn(k.shape, device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        for bits in (2, 4):
            reference = encode_frame(k, v, bits)
            fast = kernels.encode_frame(k, v, bits)
            assert all(
                same_bytes(reference.tensors()[name], x) for name, x in fast.tensors().items()
            )
            history = [fast, fast]
            got = kernels.decode_history(history, k, v)
            ref = tuple(
                torch.cat([decode_frame(reference)[i]] * 2 + [x], 2) for i, x in enumerate((k, v))
            )
            assert all(same_bytes(x, y) for x, y in zip(got, ref))
        qh, kh = kernels.hadamard_pair(k, k)
        assert same_bytes(qh, hadamard64(k)) and same_bytes(kh, hadamard64(k))
    torch.cuda.synchronize()
    print("PASS: packed codes, scale/zero metadata, decoded history and paired H64")


if __name__ == "__main__":
    main()
