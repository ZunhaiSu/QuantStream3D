"""Sim(3) aligned ATE and adjacent-frame RPE using EVO 1.31.1."""

import argparse
import copy
import json
from pathlib import Path


def evaluate(reference_file, prediction_file, max_difference=0.01, alignment="sim3"):
    from evo.core import metrics, sync
    from evo.tools import file_interface

    reference = file_interface.read_tum_trajectory_file(reference_file)
    prediction = file_interface.read_tum_trajectory_file(prediction_file)
    reference, prediction = sync.associate_trajectories(
        reference, prediction, max_diff=max_difference
    )
    if reference.num_poses < 3:
        raise ValueError("At least three timestamp-associated poses required")
    aligned = copy.deepcopy(prediction)
    if alignment not in ("none", "se3", "sim3"):
        raise ValueError("alignment must be none, se3 or sim3")
    if alignment != "none":
        aligned.align(reference, correct_scale=alignment == "sim3")
    result = {
        "poses": reference.num_poses,
        "alignment": alignment,
        "timestamp_max_difference_seconds": max_difference,
    }
    for name, metric in [
        ("ATE_m", metrics.APE(metrics.PoseRelation.translation_part)),
        (
            "RPE_translation_m",
            metrics.RPE(
                metrics.PoseRelation.translation_part,
                delta=1,
                delta_unit=metrics.Unit.frames,
                all_pairs=False,
            ),
        ),
        (
            "RPE_rotation_deg",
            metrics.RPE(
                metrics.PoseRelation.rotation_angle_deg,
                delta=1,
                delta_unit=metrics.Unit.frames,
                all_pairs=False,
            ),
        ),
    ]:
        metric.process_data((reference, aligned))
        result[name] = {
            "rmse": float(metric.get_statistic(metrics.StatisticsType.rmse)),
            "count": len(metric.error),
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", required=True)
    p.add_argument("--prediction", required=True)
    p.add_argument("--alignment", choices=["none", "se3", "sim3"], default="sim3")
    p.add_argument("--max-difference", type=float, default=0.01)
    p.add_argument("--output", default="outputs/tum_metrics.json")
    a = p.parse_args()
    if a.max_difference < 0:
        p.error("Timestamp tolerance must be nonnegative")
    result = evaluate(a.reference, a.prediction, a.max_difference, a.alignment)
    target = Path(a.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
