"""Export an existing verified QAD checkpoint; no training or evaluation."""

import argparse
import json

from quantstream3d.checkpoints import export_weights


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--backbone", choices=["streamvggt", "stream3r"], required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    result = export_weights(
        args.source, args.output, backbone=args.backbone, expected_sha256=args.sha256
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
