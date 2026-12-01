"""Strict inference-state loading and weights-only release export."""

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


def export_weights(source, output, *, backbone, expected_sha256, shard_bytes=1024**3):
    """Export a verified 2k checkpoint without optimizer, RNG, or private paths.

    No dtype conversion is performed. Each written tensor is compared with its
    source before the model card is finalized. All work is on CPU.
    """
    from safetensors.torch import load_file, save_file

    if backbone not in ("streamvggt", "stream3r") or shard_bytes < 1:
        raise ValueError("Invalid backbone or shard size")
    source, output = Path(source), Path(output)
    if output.exists():
        raise FileExistsError(output)
    actual_sha = sha256_file(source)
    if actual_sha != expected_sha256:
        raise ValueError("Source checkpoint SHA256 mismatch")
    payload = torch.load(source, map_location="cpu", weights_only=True, mmap=True)
    if payload.get("completed_updates") != 2000:
        raise ValueError("Release checkpoint must have exactly 2,000 completed updates")
    policy = payload.get("policy_id", payload.get("policy", ""))
    if "KCVC-GS64-K2V2-First4-GA14_4-QK_H64" not in policy:
        raise ValueError("Source checkpoint has a different quantization policy")
    state = payload.get("model")
    if not isinstance(state, dict) or not state:
        raise ValueError("Missing complete model state")
    groups, current, size, total = [], [], 0, 0
    for name, tensor in state.items():
        if not isinstance(name, str) or not isinstance(tensor, torch.Tensor):
            raise ValueError("Model state must contain named tensors only")
        if tensor.layout != torch.strided or not bool(torch.isfinite(tensor).all()):
            raise ValueError("Only finite dense model tensors can be exported")
        count = tensor.numel() * tensor.element_size()
        if current and size + count > shard_bytes:
            groups.append(current)
            current, size = [], 0
        current.append(name)
        size += count
        total += count
    if current:
        groups.append(current)
    output.mkdir(parents=True, exist_ok=False)
    weight_map, files = {}, {}
    for number, names in enumerate(groups, 1):
        filename = f"model-{number:05d}-of-{len(groups):05d}.safetensors"
        # Clone per shard to break any shared storages while bounding RAM use.
        tensors = {name: state[name].detach().cpu().contiguous().clone() for name in names}
        save_file(tensors, str(output / filename), metadata={"format": "pt"})
        reread = load_file(str(output / filename), device="cpu")
        if reread.keys() != tensors.keys() or any(
            reread[name].dtype != state[name].dtype or not torch.equal(reread[name], state[name])
            for name in names
        ):
            raise ValueError("Exported tensors differ from their source")
        files[filename] = {
            "sha256": sha256_file(output / filename),
            "bytes": (output / filename).stat().st_size,
        }
        weight_map.update({name: filename for name in names})
        del tensors, reread
    index = {"metadata": {"total_size": total}, "weight_map": weight_map}
    (output / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n")
    metadata = {
        "method": "QuantStream3D",
        "backbone": backbone,
        "completed_updates": 2000,
        "policy": "KCVC-GS64-K2V2-First4-GA14_4-QK_H64",
        "source_checkpoint_sha256": actual_sha,
        "tensor_count": len(state),
        "tensor_bytes": total,
        "weights_dtype_preserved": True,
        "all_exported_tensors_equal_source": True,
        "optimizer_rng_and_private_paths_included": False,
        "files": files,
    }
    (output / "quantstream3d.json").write_text(json.dumps(metadata, indent=2) + "\n")
    lines = [f"{record['sha256']}  {filename}" for filename, record in files.items()]
    for filename in ("model.safetensors.index.json", "quantstream3d.json"):
        lines.append(f"{sha256_file(output / filename)}  {filename}")
    (output / "SHA256SUMS").write_text("\n".join(lines) + "\n")
    return metadata
