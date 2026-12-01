import numpy as np
import pytest
from PIL import Image

from quantstream3d.visualization import export_pointcloud


@pytest.mark.parametrize("backbone", ["streamvggt", "stream3r"])
def test_pointcloud_export_preserves_coordinates_and_rgb(tmp_path, backbone):
    images = tmp_path / "rgb"
    images.mkdir()
    Image.new("RGB", (2, 1), (12, 34, 56)).save(images / "000.png")
    points = np.array([[[[1, 2, 3], [4, 5, 6]]]], dtype=np.float32)
    confidence = np.array([[[0.5, 1.0]]], dtype=np.float32)
    path = tmp_path / "prediction.npz"
    if backbone == "streamvggt":
        np.savez(path, pts3d_in_other_view=points, conf=confidence)
    else:
        np.savez(path, world_points=points[None], world_points_conf=confidence[None])
    output = tmp_path / "scene.ply"
    assert export_pointcloud(path, images, output, stride=1, percentile=0) == 2
    header, data = output.read_text().split("end_header\n")
    assert "element vertex 2" in header
    actual = np.loadtxt(data.splitlines())
    assert np.array_equal(actual[:, :3], points.reshape(-1, 3))
    assert np.array_equal(actual[:, 3:], [[12, 34, 56], [12, 34, 56]])
