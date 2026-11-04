"""WanWorld with the fixed random Wan-aligned LiteAction encoder."""

from starVLA.model.framework.WanWorldBase import WanWorldBase
from starVLA.model.modules.wanworld import LiteActionEncoder
from starVLA.training.trainer_utils import initialize_overwatch

logger = initialize_overwatch(__name__)


class WanWorldLite(WanWorldBase):
    """LiteAction + single-softmax asymmetric shared attention."""

    def _create_action_encoder(self, fw):
        del fw
        logger.info("Initializing WanWorld Action Transformer from scratch")
        return LiteActionEncoder()
