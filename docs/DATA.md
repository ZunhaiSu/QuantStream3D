# Data and model assets

Images and ground-truth files are obtained from the original datasets and are
not redistributed. Obtain adapted model parameters through the
[checkpoint instructions](CHECKPOINTS.md). For training initialization, obtain
the original backbone checkpoint separately. The loader accepts tensor-only PT
files and safetensors, including sharded directories, and loads model keys
strictly. A QAD checkpoint saved by this package is also accepted.

## Training clip contract

`manifest.json` is a JSON list of NPZ paths relative to that manifest:

```json
["clip_000000.npz", "clip_000001.npz"]
```

Each NPZ contains only array data, loaded with `allow_pickle=False`:

| Key | Shape | Type and meaning |
| --- | --- | --- |
| `images` | `[10,3,H,W]` | float32 RGB in `[0,1]`, chronological order |
| `valid_mask` | `[10,H,W]` | Boolean validity mask from the actual dataset |

Height/width are fixed within a clip and divisible by 14. Every view must have
at least one valid pixel. No empty-mask replacement or inferred image-range
conversion is performed by the trainer. View count can be changed explicitly
with `--views`; ten views is the reported training convention.

## Exporting original dataset samples

Configure an original StreamVGGT dataset using its own processed data and
crop/augmentation settings. Expose a zero-argument factory in a local module:

```python
# my_dataset.py; use your own processed dataset root
def build_train():
    from dust3r.datasets.mvs_synth import MVS_Synth_Multi
    return MVS_Synth_Multi(
        ROOT="data/processed_mvs_synth", split="train", num_views=10,
        resolution=[(518, 392)], transform="SeqColorJitter", aug_crop=16,
        seed=None, allow_repeat=False, n_corres=0,
    )
```

Make that module importable, install the original dataset dependencies, and run:

```bash
PYTHONPATH=. python examples/export_clips.py \
  --upstream /path/to/StreamVGGT --factory my_dataset:build_train \
  --count 100 --input-range minus-one-one --output data/clips
```

This conversion uses `(image+1)/2` exactly once for declared upstream ImgNorm
inputs and retains the actual masks and view ordering. The factory controls
dataset split, crops, augmentations and sampling; it must never return test
clips for training. For multiple datasets, prepare a deterministic manifest in
the desired mixture/order. The original training used MVS-Synth and
PointOdyssey-TRAIN in a 1:5 mixture; validation is a separate fixed split.
Cached NPZ clips freeze the exported augmentation and are a compact example
interface, not a claim of identical online epoch sampling.

Inference's folder loader is deliberately small. Exact benchmark reproduction
requires the original benchmark loaders, source-frame indices, crop/resize and
ground-truth association rules, rather than the demonstration resize.
