"""Run without StreamVGGT weights: packed storage, QDQ and STE examples."""

import argparse
import json

import torch

from quantstream3d.quantization import decode_frame, encode_frame, fake_quantize, hadamard64


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--backend", choices=["torch", "triton"], default="torch")
    args = parser.parse_args()
    torch.manual_seed(0)
    k = hadamard64(torch.randn(1, 16, 65, 64, device=args.device))
    v = torch.randn_like(k)
    encode = encode_frame
    if args.backend == "triton":
        from quantstream3d.kernels import encode_frame as encode
    packed = encode(k, v, bits=2)
    dk, dv = decode_frame(packed)
    report = {
        "persistent_tensor_bytes": packed.storage_bytes(),
        "logical_scalars": k.numel() + v.numel(),
        "storage_bits_per_scalar": 8 * packed.storage_bytes() / (k.numel() + v.numel()),
        "key_MSE": float((k - dk).square().mean()),
        "value_MSE": float((v - dv).square().mean()),
        "is_model_or_benchmark_result": False,
    }
    x = k.detach().requires_grad_()
    fake_quantize(x, 2).sum().backward()
    assert torch.equal(x.grad, torch.ones_like(x))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
