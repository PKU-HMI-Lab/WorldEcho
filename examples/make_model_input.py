"""Create synthetic interface inputs, not benchmark data or reference predictions."""

import argparse
import json
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("output", type=Path)
args = parser.parse_args()
args.output.mkdir(parents=True, exist_ok=False)
images = {}
for index, camera in enumerate(["cam_high", "cam_left_wrist", "cam_right_wrist"]):
    image = np.zeros((64, 64, 3), dtype=np.uint8)
    image[..., index] = 128
    np.save(args.output / f"{camera}.npy", image)
    images[camera] = f"{camera}.npy"
actions = np.zeros((32, 20), dtype=np.float32)
# Zero translation and identity relative rotation (first two matrix columns).
actions[:, [3, 7, 13, 17]] = 1
np.save(args.output / "actions.npy", actions)
row = dict(
    chunk_id="synthetic_interface_example",
    initial_images=images,
    actions="actions.npy",
    action_fps=30,
    instruction="",
    initial_state=None,
    seed=0,
)
(args.output / "sample.json").write_text(json.dumps(row, indent=2) + "\n")
(args.output / "manifest.jsonl").write_text(json.dumps(row) + "\n")
