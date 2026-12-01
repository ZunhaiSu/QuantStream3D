"""Depth metric example with an explicit validity mask and no scale fitting."""

import argparse
import json
from pathlib import Path

import numpy as np


def evaluate_depth(prediction, reference, valid):
    if (
        prediction.shape != reference.shape
        or valid.shape != reference.shape
        or valid.dtype != np.bool_
    ):
        raise ValueError("Matching prediction/reference arrays and Boolean validity mask required")
    if (
        not valid.any()
        or not np.isfinite(reference[valid]).all()
        or not np.isfinite(prediction[valid]).all()
    ):
        raise ValueError(
            "Nonempty finite valid pixels required; nonfinite predictions are not dropped"
        )
    p, g = prediction[valid].astype(np.float64), reference[valid].astype(np.float64)
    if np.any(p <= 0) or np.any(g <= 0):
        raise ValueError("Positive depths required on all valid pixels")
    return {
        "AbsRel": float(np.mean(np.abs(p - g) / g)),
        "RMSE": float(np.sqrt(np.mean((p - g) ** 2))),
        "delta1": float(np.mean(np.maximum(p / g, g / p) < 1.25)),
        "valid_pixels": int(valid.sum()),
        "alignment": "none",
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--prediction", required=True, help="NPY depth in the same units and shape as GT"
    )
    p.add_argument("--reference", required=True)
    p.add_argument("--valid-mask", required=True)
    p.add_argument("--output", default="outputs/depth_metrics.json")
    a = p.parse_args()
    result = evaluate_depth(
        *(np.load(path, allow_pickle=False) for path in [a.prediction, a.reference, a.valid_mask])
    )
    target = Path(a.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
