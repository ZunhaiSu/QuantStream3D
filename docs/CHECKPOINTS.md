# Pretrained checkpoints

Both backbones use **2,000 updates of Geometry-Aligned Quantization-Aware
Distillation**. The released model parameters retain their native precision;
2/4-bit quantization applies to the historical global-attention KV cache.
The shared per-channel policy protects the first frame or global attention in
layer 14 at 4 bits and uses paired Q/K H64 rotation.

| Checkpoint | Download | Size |
|:--|:--|--:|
| QuantStream3D–StreamVGGT | [Hugging Face](https://huggingface.co/zunhai/QuantStream3D-StreamVGGT) | 5.03 GB |
| QuantStream3D–STream3R | [Hugging Face](https://huggingface.co/zunhai/QuantStream3D-STream3R) | 4.76 GB |

## Download

From the repository root:

```bash
python -m pip install -e '.[weights]'
python scripts/download_checkpoint.py --model streamvggt
python scripts/download_checkpoint.py --model stream3r
```

Each command downloads the selected model into
`checkpoints/quantstream3d_<model>`. The helper pins the release revision and
verifies file sizes and SHA256 digests against the
[checkpoint manifest](../configs/checkpoints.json).

## Load

Pass the downloaded directory directly as `--checkpoint` to the corresponding
inference example. The loader also accepts tensor-only `.pt` files and single
`.safetensors` files. Model loading is strict: missing or unexpected tensor keys
raise an error.

Each release includes five safetensors shards, `model.safetensors.index.json`,
`recipe.json`, `quantstream3d.json`, and `SHA256SUMS`. For manual verification:

```bash
cd checkpoints/quantstream3d_streamvggt
shasum -a 256 -c SHA256SUMS
```

## Licenses

StreamVGGT-derived weights are distributed under CC BY-NC-SA 4.0; STream3R-derived
weights retain the S-Lab License 1.0. See each model card and the
[third-party notices](../THIRD_PARTY_NOTICES.md) for the applicable terms.
