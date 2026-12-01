# Evaluation examples and protocol boundaries

## TUM trajectory

`export_tum.py` reads the original nine-dimensional camera encoding and calls
the upstream conversion routine with `build_intrinsics=False`. The returned
world-to-camera extrinsics are inverted to camera-to-world transforms. Export
camera encodings use scalar-last quaternion order `[qx,qy,qz,qw]`, matching the
original conversion; zero quaternions are rejected. Export
timestamps are the real RGB timestamps for precisely the selected input frames,
not fabricated frame numbers. TUM output order is
`timestamp tx ty tz qx qy qz qw`.

`evaluate_tum.py` uses EVO 1.31.1. It associates timestamps with an explicit
tolerance (default 0.01 seconds), optionally aligns SE(3) or Sim(3), and reports:

- translation ATE RMSE in metres, one error per associated pose;
- adjacent-frame translation RPE RMSE in metres;
- adjacent-frame rotation RPE RMSE in degrees.

All three metrics use the same aligned trajectory. RPE uses delta=1 frame and
`all_pairs=False`. For a fully associated 90-frame sequence, counts are 90 for
ATE and 89 for both RPEs. The command reports actual counts. Alignment is an
evaluation choice and never feeds back into the quantizer or training recipe.

Select the exact original sequences, source frames, association tolerance and
aggregation rule before comparing with a paper table. The example processes
one explicit sequence; it does not claim a full eight-sequence TUM reproduction.

## Depth

`evaluate_depth.py` computes AbsRel, RMSE and delta1 on the supplied Boolean
validity mask. Prediction and GT must already have matching shapes and units.
No median scaling, scale/shift fitting, clipping or crop is applied. Nonfinite
or nonpositive predictions on valid pixels cause failure, rather than being
dropped. Use the benchmark's original preprocessing, units, valid range,
alignment and sequence aggregation if reproducing a benchmark table.

## Other benchmarks

The upstream StreamVGGT checkout contains task-specific depth, pose and
multi-view-reconstruction evaluation code. Use those original loaders/scorers
for Sintel, KITTI, Bonn, NeuralRGBD and reconstruction protocols, with the same
fixed quantized adapter and checkpoint. ICP/TSDF/point sampling and normal
consistency protocols are not replaced by simplified metrics here. This package
ships focused TUM/depth examples rather than claiming all benchmark pipelines.

## Comparisons

Full-method evaluation uses the adapted checkpoint and fixed mixed-precision
policy. Original unrotated inference, an unquantized H64 control, and quantized
inference without adaptation serve different comparisons. Keep input frames,
preprocessing, alignment, and aggregation matched when reporting ATE/RPE or
relative changes.
