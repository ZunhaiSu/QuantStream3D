"""Export a colored PLY for viewing in MeshLab, CloudCompare, or another 3D viewer."""

import argparse

from quantstream3d.visualization import export_pointcloud


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--images", required=True)
    parser.add_argument("--output", default="outputs/scene.ply")
    parser.add_argument("--stride", type=int, default=4)
    parser.add_argument("--confidence-percentile", type=float, default=50)
    args = parser.parse_args()
    count = export_pointcloud(
        args.predictions,
        args.images,
        args.output,
        stride=args.stride,
        percentile=args.confidence_percentile,
    )
    print(f"Exported {count:,} colored points to {args.output}")


if __name__ == "__main__":
    main()
