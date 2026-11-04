"""RoboTwin training data sources."""

from dataclasses import dataclass


ROBOTWIN_50_TASKS = (
    "adjust_bottle",
    "beat_block_hammer",
    "blocks_ranking_rgb",
    "blocks_ranking_size",
    "click_alarmclock",
    "click_bell",
    "dump_bin_bigbin",
    "grab_roller",
    "handover_block",
    "handover_mic",
    "hanging_mug",
    "lift_pot",
    "move_can_pot",
    "move_pillbottle_pad",
    "move_playingcard_away",
    "move_stapler_pad",
    "open_laptop",
    "open_microwave",
    "pick_diverse_bottles",
    "pick_dual_bottles",
    "place_a2b_left",
    "place_a2b_right",
    "place_bread_basket",
    "place_bread_skillet",
    "place_burger_fries",
    "place_can_basket",
    "place_cans_plasticbox",
    "place_container_plate",
    "place_dual_shoes",
    "place_empty_cup",
    "place_fan",
    "place_mouse_pad",
    "place_object_basket",
    "place_object_scale",
    "place_object_stand",
    "place_phone_stand",
    "place_shoe",
    "press_stapler",
    "put_bottles_dustbin",
    "put_object_cabinet",
    "rotate_qrcode",
    "scan_object",
    "shake_bottle",
    "shake_bottle_horizontally",
    "stack_blocks_three",
    "stack_blocks_two",
    "stack_bowls_three",
    "stack_bowls_two",
    "stamp_seal",
    "turn_switch",
)

@dataclass(frozen=True)
class DatasetSource:
    kind: str
    rel_path: str
    task: str
    value_gt: float


def training_sources() -> list[DatasetSource]:
    specs: list[DatasetSource] = []
    for task in ROBOTWIN_50_TASKS:
        specs.append(DatasetSource("clean_lerobot", f"demo_clean_zed2i_visible/{task}", task, 1.0))
        specs.append(DatasetSource("enhanced_canonical", f"perturbed/pca/tasks/{task}", task, 0.0))
        specs.append(DatasetSource("enhanced_canonical", f"perturbed/raw/tasks/{task}", task, 0.0))
        specs.append(DatasetSource("enhanced_canonical", f"random_feasible/uniform/tasks/{task}", task, 0.0))
        specs.append(DatasetSource("enhanced_canonical", f"random_feasible/weighted/tasks/{task}", task, 0.0))
        specs.append(DatasetSource("enhanced_canonical", f"counterfactual_replay/tasks/{task}", task, 0.0))
        specs.append(DatasetSource("enhanced_canonical", f"exploration/tasks/{task}", task, 0.0))
    return specs
