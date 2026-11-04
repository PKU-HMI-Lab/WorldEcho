# External software and models

WorldEcho bundles five inference files from
[AnyPos](https://github.com/EmbodiedFoundation/AnyPos/tree/7955567928e2bd727a428969cf9164a83b655ab9)
under `worldecho/_vendor/anypos/`, with the [MPL-2.0 license](worldecho/_vendor/anypos/LICENSE).
Compared with that upstream version, `idm.py` also supports non-14-dimensional
outputs by initializing normalization means to zero and standard deviations to
one. The other four inference files retain the upstream implementation.
Other model weights and source repositories are not bundled in this code tree.
MUSIQ / PyIQA, VFIMamba, SAM3, Qwen3-VL, DINOv2 and Wan retain their own licenses
and notices. The WorldSync adapter requires the separately installed model branch.

Use the [locked scoring uv environment](environments/scoring/README.md) for the
validated CUDA Mamba wheel and SAM3 runtime. Prepare the exact external source
snapshots and weights manually at the paths listed in
[Weights and Examples](docs/release.md).

WorldEcho itself is released under the MIT license (see `LICENSE`). The
components above remain under their own licenses.
