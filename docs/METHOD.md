# Implementation details

## Quantization and bit policy

The default uses per-channel quantization for both keys and values (KCVC).
Each group contains 64 adjacent tokens from one original frame, head, and
channel. Repeat the final real token to pad an incomplete group. Frame
boundaries are preserved. The utility quantizer also supports per-token K/V
quantization (KTVT), grouping 64 channels within one token.

For a group with minimum `lo`, maximum `hi`, and `L = 2**bits - 1`:

```text
scale = (hi - lo) / L
zero  = round(-lo / scale)
codes = clamp(round(x / scale) + zero, 0, L)
decoded = scale * (codes - zero)
```

Both round operations use nearest-even rounding. Scale and zero are FP32.
For a constant group, store `scale=1`, `zero=-lo`, and zero codes. INT2 uses
four codes per byte and INT4 uses two, least-significant code first. Quantizer
clamping is part of affine RTN; invalid NaN/Inf inputs are rejected, not cleaned.

Ordinary history uses 2-bit K/V. Writes from the original first frame **or**
`global_blocks[14]` use 4-bit K/V. Camera, register, and patch tokens follow
the same rule. Model weights and queries retain their native precision.
The retained uint8 precision marker is included in storage accounting.

## Rotation

Preserve original Q/K normalization and 2D RoPE. Then apply the same normalized
Sylvester H64 transform to Q and K, using six FP32 butterfly stages and restoring
each operand's native dtype. V is not rotated, and no inverse K transform is
applied when reading history. The unquantized-H control has the same transform.

## StreamVGGT integration

The adapter replaces only the installed model instance's global-attention
methods. It preserves original qkv/projection modules, SDPA, full blocks, FFNs
and prediction heads. A block post-hook publishes its current K/V for future
frames only after the original block has returned. At its own attention call,
the current frame remains native and all supplied history/current tokens are
visible (`is_causal=False` for this already causal sequence of frames).

The adapter owns packed history. Upstream cache slots receive shape/epoch/layer
markers, preventing a second full-precision historical copy. Dense decoded
history is local to an attention call. Reset at every clip boundary; restore
original methods and remove hooks on exit, including exceptions. The camera
head's separate native cache is unchanged.

## Kernel scope

- `_h64_pair`: Q/K H64 in one launch with two side programs.
- `_encode_pair`: original group extrema, FP32 divisions/rounding and real
  byte packing for K and V in one grid. FP fusion is disabled.
- `_history_cat_integer_batch`: direct packed decode into concatenated
  history-plus-current operands using integer addresses and a temporary
  descriptor table. Native PyTorch SDPA performs attention afterward.

Both backends share the same affine grid and cache update rule. CUDA tests
verify packed bytes, reconstructed operands, and paired rotation against the
Torch reference. Selecting `--backend triton` requires CUDA and Triton;
unsupported inputs raise an error rather than changing the algorithm.
