"""
Base framework for WanWorld training and strict pretrained loading.
Checkpoint loading restores configuration, normalization statistics and weights;
the caller handles device placement.
"""

import importlib
from pathlib import Path
from typing import Dict, List

import torch
from transformers import PretrainedConfig, PreTrainedModel
from omegaconf import OmegaConf

from starVLA.model.framework.share_tools import dict_to_namespace, read_mode_config
from starVLA.model.tools import FRAMEWORK_REGISTRY
from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)

_FRAMEWORK_MODULE_HINTS = {
    "WanWorld": "starVLA.model.framework.WanWorld",
}


def _import_framework_module(framework_id: str) -> None:
    if framework_id not in _FRAMEWORK_MODULE_HINTS:
        raise ValueError(f"Unsupported framework {framework_id!r}; this release supports only WanWorld")
    importlib.import_module(_FRAMEWORK_MODULE_HINTS[framework_id])


def build_framework(cfg):  # The single entry point for building different model frameworks
    """
    Build a framework model from config.
    Args:
        cfg: Config object containing `cfg.framework.name`.
    Returns:
        nn.Module: Instantiated framework model.
    """
    if not hasattr(cfg, "framework") or not hasattr(cfg.framework, "name"):
        raise ValueError("Missing `cfg.framework.name`. The framework API now only accepts `framework.name`.")

    framework_id = cfg.framework.name
    removed_feature = getattr(cfg.framework, "use_action_forcing_idm", False)
    if str(removed_feature).strip().lower() in {"1", "true", "yes", "y", "on"}:
        raise ValueError("IDM Action-Forcing was removed; this release supports the AFE training path")
    _import_framework_module(framework_id)
    if framework_id not in FRAMEWORK_REGISTRY._registry:
        available = sorted(FRAMEWORK_REGISTRY._registry.keys())
        raise NotImplementedError(f"Framework `{framework_id}` is not implemented. Available frameworks: {available}")

    model_class = FRAMEWORK_REGISTRY[framework_id]
    return model_class(cfg)


class baseframework(PreTrainedModel):
    """
    Lightweight base class for the WanWorld model.
    Subclasses are expected to:
      - Accept a structured config
      - Register components in __init__
    """

    def __init__(self, hf_config=PretrainedConfig()) -> None:
        """
        Initialize base nn.Module. Subclasses add components.
        """

        super().__init__(hf_config)

    # ------------------------------------------------------------------
    # Soft-constraint interface: subclasses should override these.
    # Default implementations raise NotImplementedError so that IDE
    # tooling (e.g. pylance, mypy) flags missing overrides, while
    # still allowing PreTrainedModel instantiation (no ABC).
    # ------------------------------------------------------------------

    def forward(self, examples: List[dict], **kwargs) -> dict:
        """Training forward pass.

        Args:
            examples: List[dict], each dict requires at least:
                - image: List[PIL.Image]
                - lang: str
                - action: np.ndarray shaped [T, action_dim]

        Returns:
            dict: Contains the world-model training loss as a scalar tensor.
                  May contain extra keys for logging (e.g. ``"kl_loss"``).
        """
        raise NotImplementedError(f"{type(self).__name__} must implement the WanWorld training forward pass.")

    # ------------------------------------------------------------------
    # Unified loss interface for Trainer
    # ------------------------------------------------------------------

    def inference_metadata(self) -> Dict[str, int]:
        """Return per-framework metadata exposed to inference clients."""
        return {}

    def supports_training_tag(self, tag: str) -> bool:
        return tag == "vla" and type(self).forward is not baseframework.forward

    def compute_loss(self, tag: str, batch, loss_scale: dict = None) -> Dict[str, torch.Tensor] | None:
        """Compute the WanWorld loss for the configured action/video batch."""
        if not self.supports_training_tag(tag):
            return None
        scale = (loss_scale or {}).get(tag, 1.0)
        out = self.forward(batch)
        return {k: v * scale for k, v in out.items() if isinstance(v, torch.Tensor)}

    @classmethod
    def from_pretrained(
        cls,
        pretrained_checkpoint: str,
        **kwargs,
    ) -> None:
        """
        Restore a model instance from a saved checkpoint.

        Workflow:
            1. Resolve checkpoint path
            2. Load config + dataset normalization statistics
            3. Build model with loaded config
            4. Load state_dict strictly (reports missing/unexpected keys)
            5. Attach normalization stats for later un-normalization

        Args:
            pretrained_checkpoint: Path to a .safetensors file in run/checkpoints or run/final_model.
            **kwargs: Extra constructor overrides passed to subclass.

        Returns:
            baseframework: Instantiated model (left on CPU; caller decides device).

        Raises:
            RuntimeError: If state_dict key mismatch occurs under strict=True.
            FileNotFoundError: If underlying files are missing (surfaced earlier).
        """
        pretrained_checkpoint = Path(pretrained_checkpoint)
        model_config, norm_stats = read_mode_config(pretrained_checkpoint)  # read config and norm_stats

        config = dict_to_namespace(model_config)
        model_config = config
        model_config.trainer.pretrained_checkpoint = None
        # When loading from ckpt, skip pretrained weight loading and init_mot; only build structure then load_state_dict
        OmegaConf.update(model_config, "framework.load_pretrained_weights", False)
        FrameworkModel = build_framework(cfg=model_config)
        # Preserve the training normalization contract for inference adapters.
        FrameworkModel.norm_stats = norm_stats
        # Restore all model parameters strictly.
        if pretrained_checkpoint.suffix == ".safetensors":
            from safetensors.torch import load_file

            model_state_dict = load_file(str(pretrained_checkpoint))
        else:
            model_state_dict = torch.load(pretrained_checkpoint, map_location="cpu")
        model_keys = set(FrameworkModel.state_dict().keys())
        checkpoint_keys = set(model_state_dict.keys())
        try:
            FrameworkModel.load_state_dict(model_state_dict, strict=True)
        except RuntimeError as e:
            # must keep all keys matched
            common_keys = model_keys.intersection(checkpoint_keys)
            missing_keys = model_keys - common_keys
            unexpected_keys = checkpoint_keys - common_keys
            if missing_keys:
                logger.warning(f"Missing keys in state_dict: {missing_keys}")
            if unexpected_keys:
                logger.warning(f"Unexpected keys in state_dict: {unexpected_keys}")

            raise e

        return FrameworkModel
