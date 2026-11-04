# External software

WorldSync bundles the rotation conversions and their type definitions from
[PyTorch3D v0.7.6](https://github.com/facebookresearch/pytorch3d/tree/f34104cf6ebefacd7b7e07955ee7aaa823e616ac)
in `starVLA/_vendor/pytorch3d/`, under its [BSD license](starVLA/_vendor/pytorch3d/LICENSE).
These two files retain the upstream implementation. Native operators and
rendering code are not included.

## NVIDIA Isaac-GR00T

The files under `starVLA/dataloader/gr00t_lerobot/` are derived from
[NVIDIA Isaac-GR00T](https://github.com/NVIDIA/Isaac-GR00T) and remain under the
[Apache License 2.0](LICENSES/Apache-2.0.txt):

- `embodiment_tags.py`, `datasets.py`, `video.py`, `schema.py`
- `transform/base.py`, `transform/concat.py`, `transform/state_action.py`,
  `transform/video.py`, `transform/__init__.py`

All other files in this repository are MIT licensed.
