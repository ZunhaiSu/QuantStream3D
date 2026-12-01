import pytest
import torch

from quantstream3d.quantization import decode_frame, encode_frame, hadamard64

pytestmark = [
    pytest.mark.cuda,
    pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available"),
]


def raw_equal(a, b):
    return (
        a.shape == b.shape
        and a.dtype == b.dtype
        and torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))
    )


@pytest.mark.parametrize("tokens,bits,batch", [(17, 2, 1), (65, 4, 2), (1004, 2, 1)])
def test_real_cuda_payload_decode_and_hadamard(tokens, bits, batch):
    pytest.importorskip("triton")
    from quantstream3d import kernels

    torch.manual_seed(0)
    k = torch.randn(batch, 16, tokens, 64, device="cuda")
    v = torch.randn_like(k, dtype=torch.bfloat16)
    with torch.no_grad():
        slow = encode_frame(k, v, bits)
        fast = kernels.encode_frame(k, v, bits)
        assert all(raw_equal(t, fast.tensors()[n]) for n, t in slow.tensors().items())
        got = kernels.decode_history([fast, fast], k, v)
        reference = tuple(
            torch.cat([decode_frame(slow)[i]] * 2 + [x], 2) for i, x in enumerate((k, v))
        )
        assert all(raw_equal(a, b) for a, b in zip(got, reference))
        hq, hk = kernels.hadamard_pair(k, k)
        assert raw_equal(hq, hadamard64(k)) and raw_equal(hk, hadamard64(k))
