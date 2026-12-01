"""Export StreamVGGT camera encodings to a camera-to-world TUM trajectory."""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--upstream", required=True)
    p.add_argument("--predictions", required=True)
    p.add_argument(
        "--timestamps", required=True, help="One real RGB timestamp per input frame, in input order"
    )
    p.add_argument("--output", default="outputs/trajectory.txt")
    a = p.parse_args()
    sys.path.insert(0, str(Path(a.upstream).resolve() / "src"))
    from evo.core import transformations
    from streamvggt.utils.pose_enc import pose_encoding_to_extri_intri

    with np.load(a.predictions, allow_pickle=False) as data:
        pose = torch.from_numpy(data["camera_pose"].copy())
    stamps = np.loadtxt(a.timestamps, dtype=np.float64, ndmin=1)
    if (
        stamps.ndim != 1
        or pose.ndim != 2
        or pose.shape != (len(stamps), 9)
        or not np.isfinite(stamps).all()
        or not torch.isfinite(pose).all()
        or np.any(np.diff(stamps) <= 0)
    ):
        raise ValueError(
            "Finite Sx9 camera encodings and strictly increasing matched timestamps required"
        )
    # Upstream camera encodings use scalar-last quaternion order [qx,qy,qz,qw].
    if not bool((pose[:, 3:7].square().sum(-1) > 0).all()):
        raise ValueError("Zero camera quaternion is invalid")
    extrinsics, _ = pose_encoding_to_extri_intri(pose.unsqueeze(0), build_intrinsics=False)
    if not bool(torch.isfinite(extrinsics).all()):
        raise ValueError("Camera conversion produced nonfinite extrinsics")
    matrix = np.tile(np.eye(4), (len(stamps), 1, 1))
    matrix[:, :3] = extrinsics[0].numpy()
    camera_to_world = np.linalg.inv(matrix)
    lines = []
    for stamp, transform in zip(stamps, camera_to_world):
        qw, qx, qy, qz = transformations.quaternion_from_matrix(transform)
        tx, ty, tz = transform[:3, 3]
        lines.append(" ".join(f"{v:.12g}" for v in [stamp, tx, ty, tz, qx, qy, qz, qw]))
    target = Path(a.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
