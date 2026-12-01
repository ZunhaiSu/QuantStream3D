"""Download a published QuantStream3D model and verify every declared file."""

import argparse
import json
from pathlib import Path

from quantstream3d.checkpoints import sha256_file


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", choices=["streamvggt", "stream3r"], required=True)
    parser.add_argument("--output", default="checkpoints")
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "configs/checkpoints.json").read_text())
    entry = manifest["models"][args.model]
    if entry["status"] != "published":
        parser.error("Weight upload is not complete. See docs/CHECKPOINTS.md for current status.")
    from huggingface_hub import snapshot_download

    target = Path(args.output) / f"quantstream3d_{args.model}"
    snapshot_download(
        repo_id=entry["hf_repo_id"],
        revision=entry["hf_revision"],
        local_dir=target,
        allow_patterns=list(entry["files"]) + ["README.md", "LICENSE.txt", "recipe.json"],
    )
    for filename, expected in entry["files"].items():
        path = target / filename
        if path.stat().st_size != expected["bytes"] or sha256_file(path) != expected["sha256"]:
            raise ValueError(f"Checkpoint integrity check failed: {filename}")
    print(f"Verified QuantStream3D checkpoint: {target.resolve()}")


if __name__ == "__main__":
    main()
