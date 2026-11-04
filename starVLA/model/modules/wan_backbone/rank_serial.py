"""Serial scheduling for loading large weights, capping peak CPU memory per node."""

import os

import torch.distributed as dist


def run_rank_serial(fn):
    """Serial globally by default; explicit node mode lets each node load one rank at a time."""
    if not dist.is_available() or not dist.is_initialized():
        return fn()

    rank = dist.get_rank()
    world = dist.get_world_size()
    scope = os.environ.get("STARVLA_WAN_LOAD_SCOPE", "global")
    if scope == "global":
        slot, rounds = rank, world
    elif scope == "node":
        # All ranks jointly verify torchrun's homogeneous, contiguous per-node rank layout.
        metadata = (os.environ.get("LOCAL_RANK"), os.environ.get("LOCAL_WORLD_SIZE"))
        gathered = [None] * world
        dist.all_gather_object(gathered, metadata)
        if any(local_rank is None or local_world is None for local_rank, local_world in gathered):
            raise ValueError("node loading requires LOCAL_RANK and LOCAL_WORLD_SIZE on every rank")
        rounds = int(gathered[0][1])
        if rounds <= 0 or world % rounds:
            raise ValueError("node loading requires a homogeneous divisible world size")
        if any(
            int(local_world) != rounds or int(local_rank) != r % rounds
            for r, (local_rank, local_world) in enumerate(gathered)
        ):
            raise ValueError("node loading requires homogeneous contiguous local ranks")
        slot = rank % rounds
    else:
        raise ValueError(f"Unknown STARVLA_WAN_LOAD_SCOPE: {scope}")

    result = None
    for r in range(rounds):
        if slot == r:
            result = fn()
        dist.barrier()
    return result
