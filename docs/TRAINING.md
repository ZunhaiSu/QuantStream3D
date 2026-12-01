# QAD training

1. Load the teacher and student independently from the same original FP
   StreamVGGT checkpoint. Freeze the teacher and run it under `no_grad()`.
2. Select complete frame/global blocks and camera/depth/point heads for joint
   training. Freeze the patch encoder and camera/register seed parameters.
   The unused tracking head is frozen. `heads` and `blocks` are explicit
   component controls; they are not implicit changes to the default recipe.
3. For each chronological clip, apply the inference policy through identity
   STE. Q/K H64 and original attention operations remain differentiable. Do
   not detach consumed historical K/V; release cache ownership after the clip
   while keeping autograd edges reachable from predictions until backward.
4. Evaluate the selected original StreamVGGT distillation definitions in FP32.
   Loss weights are camera 20, depth 20, point map 10. The tracking term is zero
   in this example. The original raw 9D camera loss, per-view alignment and
   confidence weighting are preserved; no new geometric objective is claimed.
5. Reject invalid targets, empty masks, nonfinite losses or gradients. Update
   once per full clip, not after each frame. Never retain a cache across updates.

AdamW uses LR `1e-5`, betas `(0.9,0.95)`, weight decay `0.05`, no decay for
biases/one-dimensional parameters, and gradient clipping at norm 1.0. BF16
autocast is used for model inference; the original heads/loss retain FP32.
The example defaults to 2,000 updates and keeps the original 23,718-update
schedule horizon: 100-update warmup followed by cosine decay toward `1e-7`.
Changing `--steps` does not silently shorten the schedule horizon.

For DDP, each rank loads a teacher/student replica and processes one ten-view
clip. The whole clip and scalar loss are inside one DDP boundary. DDP averages
gradients once; there is no additional division by rank count. Use a fixed
manifest/order and the same world size for repeatable clip assignment. The
example checkpoints contain student parameters and recipe/update metadata;
there is no automatic resume or optimizer/RNG recovery path.

The trainer uses the exported clip interface in [DATA.md](DATA.md). Reproducing
the original online sampling requires the same dataset mixture, augmentation,
world size, and chronological clips; a cached manifest freezes augmentation.
Benchmark ground truth is not used for adaptation. The kernel backend is
inference-only: simulated-quantized training tensors do not provide inference
storage savings.
