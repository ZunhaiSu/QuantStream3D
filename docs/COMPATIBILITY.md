# Compatibility and supported workflows

QuantStream3D quantizes historical **global-attention K/V**. Frame attention,
model weights, queries, current-frame attention, and the camera head's separate
cache remain at native precision. Both model adapters preserve the original
normalization, RoPE, projections, FFNs, and prediction heads.

| Workflow | Entry point | Scope |
|:--|:--|:--|
| StreamVGGT packed inference | `examples/infer.py` | Torch reference and CUDA/Triton |
| StreamVGGT Geometry-Aligned QAD | `examples/train.py` | Single GPU or DDP; joint and component controls |
| STream3R causal inference | `examples/infer_stream3r.py` | Shared packed cache; native causal model and camera cache |
| Kernel checks | `examples/kernel_parity.py`, `tests/test_cuda_kernels.py` | Packed bytes, reconstruction, Q/K transform |
| End-to-end profiling | `examples/profile.py` | StreamVGGT; complete inference after preprocessing |
| Depth and trajectory evaluation | `examples/evaluate_*.py` | Explicit input arrays or a TUM sequence |

## Upstream revisions

The source checkouts used to prepare these adapters are:

| Upstream | Revision |
|:--|:--|
| [StreamVGGT](https://github.com/wzzheng/StreamVGGT) | `05682bcb05683c4c71522e9cb618fc8ca349063c` |
| [STream3R](https://github.com/NIRVANALAN/STream3R) | `7bdca8cf7ec206ff8b08c0941ad8286d72087d4f` |

Install each upstream project's dependencies in the same environment. Keep
upstream checkouts outside this repository's tracked files. A newer upstream
revision may change its cache interface; validate it before measuring results.

## STream3R

```bash
git clone https://github.com/NIRVANALAN/STream3R.git third_party/STream3R
# Install STream3R's requirements and package following its README.
python examples/infer_stream3r.py \
  --upstream third_party/STream3R \
  --checkpoint checkpoints/quantstream3d_stream3r \
  --images data/my_sequence/rgb --backend triton \
  --output outputs/stream3r.npz
```

This path processes one frame at a time in causal mode. It exports `pose_enc`,
`depth`, `depth_conf`, `world_points`, and `world_points_conf`. Full/window
attention and STream3R training are outside this inference entry point.

## Pruning and benchmark reproduction

The paper additionally evaluates composition with InfiniteVGGT, XStreamVGGT,
and FrameVGGT. Their original selectors run before survivor quantization;
original frame identity is retained for first-frame protection. The standalone
adapters here retain all tokens. They do **not** turn a backbone into one of
these pruning methods. The experiment-specific pruning integrations need their
own upstream retention policies and are not included in this initial package.

Likewise, the folder inference example is a demonstration loader. Exact paper
reproduction requires the benchmark's frame selections, preprocessing,
alignment, and aggregation. The available examples and their measurement
boundaries are documented in [EVALUATION.md](EVALUATION.md).
