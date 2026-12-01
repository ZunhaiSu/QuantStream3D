# Evaluation

## TUM trajectory

`export_tum.py` reads the original nine-dimensional camera encoding and calls
the upstream conversion routine with `build_intrinsics=False`. The returned
world-to-camera extrinsics are inverted to camera-to-world transforms. Export
camera encodings use scalar-last quaternion order `[qx,qy,qz,qw]`, matching the
original conversion; zero quaternions are rejected. Export
timestamps follow the RGB timestamps of the selected input frames. TUM output
order is `timestamp tx ty tz qx qy qz qw`.

`evaluate_tum.py` uses EVO 1.31.1. It associates timestamps with an explicit
tolerance (default 0.01 seconds), optionally aligns SE(3) or Sim(3), and reports:

- translation ATE RMSE in metres, one error per associated pose;
- adjacent-frame translation RPE RMSE in metres;
- adjacent-frame rotation RPE RMSE in degrees.

All three metrics use the same aligned trajectory. RPE uses delta=1 frame and
`all_pairs=False`. The command reports the number of associated poses and pose
pairs. Alignment is an evaluation choice and never feeds back into the quantizer
or training recipe.

Select the exact original sequences, source frames, association tolerance and
aggregation rule before comparing with a paper table. The helper evaluates one
explicit sequence; benchmark-level results require aggregation across the
original evaluation sequences.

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
fixed quantized adapter and checkpoint. The package provides TUM and depth
helpers; reconstruction evaluation uses the upstream ICP, TSDF, point-sampling,
and normal-consistency protocols.

## Comparisons

Full-method evaluation uses the adapted checkpoint and fixed mixed-precision
policy. Original unrotated inference, an unquantized H64 control, and quantized
inference without adaptation serve different comparisons. Keep input frames,
preprocessing, alignment, and aggregation matched when reporting ATE/RPE or
relative changes.
