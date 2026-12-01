# Pretrained checkpoints

QuantStream3D checkpoints contain native-precision model parameters after
**Geometry-Aligned Quantization-Aware Distillation**. The inference cache uses
predominantly 2-bit K/V, with 4-bit protection for the first frame or global
attention in layer 14. The same policy is applied to both K and V; Q/K use a
paired H64 rotation. Weight tensors are not quantized.

## StreamVGGT

- **Training:** 2,000 updates, joint transformer-block and geometry-head adaptation.
- **Backbone:** [StreamVGGT](https://github.com/wzzheng/StreamVGGT).
- **Recipe:** [streamvggt.json](../configs/streamvggt.json).
- **Weights:** [zunhai/QuantStream3D-StreamVGGT](https://huggingface.co/zunhai/QuantStream3D-StreamVGGT).
- **Size:** 5.03 GB of tensor data, 1,797 tensors, five safetensors shards.

## STream3R

- **Training:** 2,000 updates, joint transformer-block and geometry-head adaptation.
- **Backbone:** [STream3R](https://github.com/NIRVANALAN/STream3R).
- **Recipe:** the same per-channel 2/4-bit policy and paired Q/K H64.
- **Weights:** [zunhai/QuantStream3D-STream3R](https://huggingface.co/zunhai/QuantStream3D-STream3R).
- **Size:** 4.76 GB of tensor data, 1,403 tensors, five safetensors shards.

Verified source digests, per-file SHA256, exact byte sizes, and immutable model
revisions are recorded in [the checkpoint manifest](../configs/checkpoints.json).
Both releases were checked against the source tensors before publication.

From the repository root, download either model with:

```bash
python scripts/download_checkpoint.py --model streamvggt
python scripts/download_checkpoint.py --model stream3r
```

The helper downloads the pinned revision into `checkpoints/quantstream3d_<model>`
and verifies every declared file. Install the `weights` extra first:
`python -m pip install -e '.[weights]'`.

## Loading and verification

The loader accepts a tensor-only `.pt` state dictionary, a single `.safetensors`
file, or a directory with `model.safetensors.index.json` and its shards. Full
model loading is strict: missing or unexpected keys are errors. Pass the
directory directly as `--checkpoint` for a sharded release.

Each exported model is accompanied by `quantstream3d.json` and a SHA256 manifest.
Verify downloaded files before use:

```bash
cd checkpoints/quantstream3d_streamvggt
shasum -a 256 -c SHA256SUMS
```

## Preparing a weights-only release

Maintainers can export an original verified training checkpoint without
shipping optimizer state, RNG snapshots, private paths, or training logs:

```bash
python scripts/export_checkpoint.py \
  --source /path/to/verified_2000_update_checkpoint.pt \
  --sha256 SOURCE_CHECKPOINT_SHA256 \
  --backbone streamvggt \
  --output /path/to/quantstream3d_streamvggt
```

Export verifies the full source digest, update count, policy, finite tensor
values, and exact tensor equality after serialization. It preserves dtype and
splits the model into approximately 1-GiB safetensors shards. The source
checkpoint is read-only; release files are written into a new directory.

## Model use

Checkpoints are intended for research on streaming depth, pose, reconstruction,
and KV-cache compression. Their behavior inherits the underlying geometric
models and depends on image quality, motion, calibration, and scene coverage.
The five-benchmark evaluation does not establish accuracy for every scene or
sequence length. Retain the base model's applicable terms when redistributing
or using adapted weights; see [third-party notices](../THIRD_PARTY_NOTICES.md).
