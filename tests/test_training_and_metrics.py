import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from quantstream3d.training import ClipDataset, DistillationLoss


def example(name):
    path = Path(__file__).parents[1] / "examples" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_original_distillation_forward_backward():
    torch.manual_seed(0)
    target, predicted = [], []
    for _ in range(2):
        row = {
            "camera_pose": torch.randn(1, 9),
            "depth": torch.rand(1, 14, 14, 1) + 1,
            "depth_conf": torch.ones(1, 14, 14),
            "pts3d_in_other_view": torch.randn(1, 14, 14, 3),
            "conf": torch.ones(1, 14, 14),
            "valid_mask": torch.ones(1, 14, 14, dtype=torch.bool),
        }
        target.append(row)
        predicted.append(
            {
                k: (v + 0.01 * torch.randn_like(v)).detach().requires_grad_()
                for k, v in row.items()
                if v.dtype == torch.float32
            }
        )
    criterion = DistillationLoss()
    loss, details = criterion(target, predicted)
    assert loss.requires_grad and torch.isfinite(loss) and details["total"] == float(loss)
    loss.backward()
    assert all(torch.isfinite(p["camera_pose"].grad).all() for p in predicted)
    target[0]["valid_mask"].zero_()
    with pytest.raises(ValueError):
        criterion(target, predicted)


def test_clip_contract_and_no_pickle(tmp_path):
    import json

    images = np.ones((10, 3, 14, 14), dtype=np.float32) * 0.5
    masks = np.ones((10, 14, 14), dtype=bool)
    np.savez(tmp_path / "clip.npz", images=images, valid_mask=masks)
    (tmp_path / "manifest.json").write_text(json.dumps(["clip.npz"]))
    dataset = ClipDataset(tmp_path / "manifest.json")
    assert len(dataset[0]) == 10 and dataset[0][0]["img"].shape == (1, 3, 14, 14)
    masks[0] = False
    np.savez(tmp_path / "clip.npz", images=images, valid_mask=masks)
    with pytest.raises(ValueError):
        dataset[0]


def test_depth_metrics_and_nonfinite_rejection():
    fn = example("evaluate_depth").evaluate_depth
    gt = np.array([1.0, 2.0, 4.0])
    mask = np.ones(3, dtype=bool)
    result = fn(gt.copy(), gt, mask)
    assert result["AbsRel"] == result["RMSE"] == 0 and result["delta1"] == 1
    with pytest.raises(ValueError):
        fn(np.array([np.nan, 2, 4]), gt, mask)


def test_evo_sim3_identity_and_counts(tmp_path):
    pytest.importorskip("evo")
    rows = [f"{i} {i} {i*i} {i%2} 0 0 0 1" for i in range(5)]
    trajectory = tmp_path / "trajectory.txt"
    trajectory.write_text("\n".join(rows) + "\n")
    result = example("evaluate_tum").evaluate(str(trajectory), str(trajectory))
    assert result["ATE_m"]["rmse"] < 1e-12
    assert result["ATE_m"]["count"] == 5
    assert result["RPE_translation_m"]["count"] == result["RPE_rotation_deg"]["count"] == 4
