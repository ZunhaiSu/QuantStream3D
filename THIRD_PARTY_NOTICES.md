# Third-party attribution

QuantStream3D integrates with the public **StreamVGGT: Streaming
4D Visual Geometry Transformer** project:
https://github.com/wzzheng/StreamVGGT

StreamVGGT is distributed under Creative Commons
Attribution-NonCommercial-ShareAlike 4.0. Its original license is preserved in
`LICENSE.txt`; adaptations in this package are distributed under the same
license. Upstream checkpoint and dataset terms still apply separately.

`src/quantstream3d/_upstream_loss.py` contains selected original definitions from
StreamVGGT's `src/dust3r/losses.py`: MultiLoss, closed_form_scale_and_shift,
normalize_pointcloud, point_map_to_normal, CameraLoss, DepthOrPmapLoss,
TrackLoss, and DistillLoss. The objective expressions are unchanged. Only the
selected definitions and their minimal imports are retained; the AMP context
uses PyTorch's current API. The unresolved
upstream `check_and_fix_inf_nan` symbol is explicitly bound to a strict finite
identity: valid tensors are unchanged and invalid values raise an exception.

The model, RoPE, projection modules, blocks, heads and pose conversion remain
external upstream dependencies. They have not been republished as original
contributions of QuantStream3D.

The STream3R adapter uses the public model interface from
https://github.com/NIRVANALAN/STream3R. STream3R remains an external dependency
under the S-Lab License 1.0. A copy is included in `licenses/STream3R.txt` for
reference. Its terms also accompany STream3R-derived checkpoint releases; the
code license does not replace the base model's terms.

PyTorch, Triton, NumPy, Pillow and EVO are external dependencies under their
respective licenses; their source distributions are not bundled here.
