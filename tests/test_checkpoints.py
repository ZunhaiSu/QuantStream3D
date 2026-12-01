import json

import pytest
import torch

from quantstream3d.checkpoints import export_weights, load_state, sha256_file


def test_release_export_preserves_tensors_and_excludes_training_state(tmp_path):
    pytest.importorskip("safetensors")
    source = tmp_path / "training.pt"
    state = {"a": torch.arange(4, dtype=torch.float32), "b": torch.zeros(3, dtype=torch.bfloat16)}
    torch.save(
        {
            "model": state,
            "completed_updates": 2000,
            "policy_id": "KCVC-GS64-K2V2-First4-GA14_4-QK_H64-v1",
            "optimizer": {"private_training_state": torch.ones(2)},
            "private_path": "/a/nonpublic/training/path",
        },
        source,
    )
    output = tmp_path / "release"
    result = export_weights(
        source, output, backbone="streamvggt", expected_sha256=sha256_file(source), shard_bytes=16
    )
    actual = load_state(output)
    assert actual.keys() == state.keys()
    assert all(
        torch.equal(actual[k], value) and actual[k].dtype == value.dtype
        for k, value in state.items()
    )
    assert len(list(output.glob("*.safetensors"))) == 2
    for path in output.glob("*.json"):
        text = path.read_text()
        assert "private_training_state" not in text and "nonpublic" not in text
    assert result["tensor_count"] == 2
    with pytest.raises(FileExistsError):
        export_weights(source, output, backbone="streamvggt", expected_sha256=sha256_file(source))


def test_export_refuses_unverified_source(tmp_path):
    pytest.importorskip("safetensors")
    path = tmp_path / "state.pt"
    torch.save({"model": {"x": torch.ones(1)}}, path)
    with pytest.raises(ValueError, match="SHA256"):
        export_weights(path, tmp_path / "out", backbone="streamvggt", expected_sha256="0" * 64)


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
