"""Checkpoint loading and download-integrity helpers."""

import hashlib
import json
from pathlib import Path

import torch


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_state(checkpoint):
    """Load PT, safetensors, or a sharded safetensors release directory on CPU."""
    path = Path(checkpoint).expanduser()
    if path.is_dir():
        index_path = path / "model.safetensors.index.json"
        if not index_path.is_file():
            raise ValueError("Checkpoint directory requires model.safetensors.index.json")
        index = json.loads(index_path.read_text())
        mapping = index["weight_map"]
        state = {}
        for filename in sorted(set(mapping.values())):
            if Path(filename).name != filename or not filename.endswith(".safetensors"):
                raise ValueError("Invalid checkpoint shard filename")
            shard = load_state(path / filename)
            if state.keys() & shard.keys():
                raise ValueError("Duplicate tensor keys across checkpoint shards")
            if any(mapping.get(key) != filename for key in shard):
                raise ValueError("Checkpoint shard does not match its index")
            state.update(shard)
        if state.keys() != mapping.keys():
            raise ValueError("Checkpoint index and tensor keys differ")
    elif path.suffix == ".safetensors":
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
        if isinstance(state, dict):
            state = state.get("model", state)
    if not isinstance(state, dict) or not state:
        raise ValueError("Expected a nonempty tensor state dictionary")
    if any(not isinstance(k, str) or not isinstance(v, torch.Tensor) for k, v in state.items()):
        raise ValueError("Checkpoint model state must contain named tensors only")
    return state

