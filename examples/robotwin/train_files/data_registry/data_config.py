"""RoboTwin training data schema and registry."""

from starVLA.dataloader.robotwin import training_sources

from starVLA.dataloader.gr00t_lerobot.datasets import ModalityConfig
from starVLA.dataloader.gr00t_lerobot.transform.base import ComposedModalityTransform
from starVLA.dataloader.gr00t_lerobot.transform.state_action import StateActionToTensor, StateActionTransform


# ---------------------------------------------------------------------------
# DataConfig — Agilex Delta-EE (delta_ee action schema, action-following dataset)
# ---------------------------------------------------------------------------
class AgilexDeltaEeDataConfig:
    video_keys = ["video.cam_high", "video.cam_left_wrist", "video.cam_right_wrist"]
    state_keys = [
        "state.left_position_in_robot_base",
        "state.left_rotation_euler_in_robot_base",
        "state.left_gripper",
        "state.right_position_in_robot_base",
        "state.right_rotation_euler_in_robot_base",
        "state.right_gripper",
    ]
    action_keys = [
        "action.left_delta_position_in_robot_base",
        "action.left_delta_rotation_euler_in_robot_base",
        "action.left_gripper",
        "action.right_delta_position_in_robot_base",
        "action.right_delta_rotation_euler_in_robot_base",
        "action.right_gripper",
    ]
    language_keys = ["annotation.human.action.task_description"]
    observation_indices = [0]
    action_indices = list(range(16))

    def modality_config(self):
        return {
            "video": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.video_keys),
            "state": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.state_keys),
            "action": ModalityConfig(delta_indices=self.action_indices, modality_keys=self.action_keys),
            "language": ModalityConfig(delta_indices=self.observation_indices, modality_keys=self.language_keys),
        }

    def transform(self):
        return ComposedModalityTransform(
            transforms=[
                StateActionToTensor(apply_to=self.state_keys),
                StateActionTransform(
                    apply_to=self.state_keys,
                    normalization_modes={
                        "state.left_position_in_robot_base": "min_max",
                        "state.left_rotation_euler_in_robot_base": "min_max",
                        "state.left_gripper": "binary",
                        "state.right_position_in_robot_base": "min_max",
                        "state.right_rotation_euler_in_robot_base": "min_max",
                        "state.right_gripper": "binary",
                    },
                ),
                StateActionToTensor(apply_to=self.action_keys),
                StateActionTransform(
                    apply_to=self.action_keys,
                    normalization_modes={
                        "action.left_delta_position_in_robot_base": "min_max",
                        "action.left_delta_rotation_euler_in_robot_base": "min_max",
                        "action.left_gripper": "binary",
                        "action.right_delta_position_in_robot_base": "min_max",
                        "action.right_delta_rotation_euler_in_robot_base": "min_max",
                        "action.right_gripper": "binary",
                    },
                ),
            ]
        )


class AgilexDeltaEe32DataConfig(AgilexDeltaEeDataConfig):
    action_indices = list(range(32))


class ActionFollowingDeltaEe32DataConfig(AgilexDeltaEe32DataConfig):
    """Delta-EE ActionFollowing LeRobot data with common RoboTwin three-view video."""

    video_keys = ["video.cam_high", "video.cam_left_wrist", "video.cam_right_wrist"]


class ActionFollowingDeltaEeRot6D32DataConfig(ActionFollowingDeltaEe32DataConfig):
    """Delta-EE ActionFollowing Rot6D LeRobot data, 20D action/state."""

    state_keys = [
        "state.left_position_in_robot_base",
        "state.left_rotation_rot6d_in_robot_base",
        "state.left_gripper",
        "state.right_position_in_robot_base",
        "state.right_rotation_rot6d_in_robot_base",
        "state.right_gripper",
    ]
    action_keys = [
        "action.left_delta_position_in_robot_base",
        "action.left_delta_rotation_rot6d_in_robot_base",
        "action.left_gripper",
        "action.right_delta_position_in_robot_base",
        "action.right_delta_rotation_rot6d_in_robot_base",
        "action.right_gripper",
    ]

    state_normalization_modes = {
        "state.left_position_in_robot_base": "min_max",
        "state.left_gripper": "binary",
        "state.right_position_in_robot_base": "min_max",
        "state.right_gripper": "binary",
    }
    # Rot6D is already bounded component-wise in [-1, 1]. Keep every state and
    # action Rot6D block in its native representation instead of distorting it
    # with independent dataset min/max scales.
    action_normalization_modes = {
        "action.left_delta_position_in_robot_base": "min_max",
        "action.left_gripper": "binary",
        "action.right_delta_position_in_robot_base": "min_max",
        "action.right_gripper": "binary",
    }

    def transform(self):
        return ComposedModalityTransform(
            transforms=[
                StateActionToTensor(apply_to=self.state_keys),
                StateActionTransform(
                    apply_to=self.state_keys,
                    normalization_modes=self.state_normalization_modes,
                ),
                StateActionToTensor(apply_to=self.action_keys),
                StateActionTransform(
                    apply_to=self.action_keys,
                    normalization_modes=self.action_normalization_modes,
                ),
            ]
        )


ROBOT_TYPE_CONFIG_MAP = {
    "actionfollowing_delta_ee_rot6d32": ActionFollowingDeltaEeRot6D32DataConfig(),
}

ROBOT_TYPE_TO_EMBODIMENT_TAG = {
    # Uses NEW_EMBODIMENT fallback (not in base embodiment_tags.py)
}

DATASET_NAMED_MIXTURES = {
    "robotwin": [
        (source.rel_path, "actionfollowing_delta_ee_rot6d32")
        for source in training_sources()
    ]
}
