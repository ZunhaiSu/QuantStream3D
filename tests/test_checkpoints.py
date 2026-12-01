import json

import pytest
import torch

from quantstream3d.checkpoints import load_state, sha256_file


def test_sharded_safetensors_loading_preserves_keys_and_dtype(tmp_path):
    safetensors = pytest.importorskip("safetensors.torch")
    state = {"a": torch.arange(4, dtype=torch.float32), "b": torch.zeros(3, dtype=torch.bfloat16)}
    mapping = {}
    for number, (key, value) in enumerate(state.items(), 1):
        filename = f"model-{number:05d}-of-00002.safetensors"
        safetensors.save_file({key: value}, str(tmp_path / filename))
        mapping[key] = filename
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    actual = load_state(tmp_path)
    assert actual.keys() == state.keys()
    assert all(
        torch.equal(actual[k], value) and actual[k].dtype == value.dtype
        for k, value in state.items()
    )
    mapping["missing"] = mapping["a"]
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": mapping}))
    with pytest.raises(ValueError, match="tensor keys differ"):
        load_state(tmp_path)


def test_file_digest(tmp_path):
    path = tmp_path / "file"
    path.write_bytes(b"abc")
    assert sha256_file(path) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"


def test_shard_index_rejects_path_traversal(tmp_path):
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"x": "../external.safetensors"}})
    )
    with pytest.raises(ValueError, match="filename"):
        load_state(tmp_path)


def test_tensor_only_pt_loading(tmp_path):
    path = tmp_path / "model.pt"
    torch.save({"a": torch.ones(2)}, path)
    assert torch.equal(load_state(path)["a"], torch.ones(2))


def test_training_metadata_is_not_a_model_state(tmp_path):
    path = tmp_path / "invalid.pt"
    torch.save({"model": {"a": "not a tensor"}}, path)
    with pytest.raises(ValueError, match="named tensors"):
        load_state(path)
