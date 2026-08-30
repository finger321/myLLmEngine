import os
from dataclasses import dataclass

import torch
import torch.distributed as dist

@dataclass
class ParallelContext:
    rank: int 
    local_rank: int 
    world_size: int
    local_world_size: int
    device: torch.device
    backend: str

    @property
    def is_main_process(self) -> bool:
        return self.rank == 0

def init_parallel_context(
    backend: str | None = None,
) -> ParallelContext:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_world_size = int(os.environ.get("LOCAL_WORLD_SIZE", "1"))

    if torch.cuda.is_available():
        if backend is None:
            backend = "nccl" 
        num_gpus = torch.cuda.device_count()

        if local_rank < 0 or local_rank >= num_gpus:
            raise ValueError(f"Local rank {local_rank} is greater than "
                             f"number of GPUs {num_gpus}")

        torch.cuda.set_device(local_rank)
        device = torch.device(f"cuda:{local_rank}")
    else:
        if backend is None:
            backend = "gloo"

        device = torch.device("cpu")

    if world_size > 1: 
        if not dist.is_available():
            raise ImportError("Distributed package not found")

        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                init_method="env://",
                world_size=world_size,
                rank=rank,
            )

    return ParallelContext(
        rank = rank,
        local_rank=local_rank,
        world_size=world_size,
        local_world_size=local_world_size,
        device=device,
        backend=backend)

def destroy_parallel_context() -> None:
    """销毁当前进程的分布式进程组。"""
    if not dist.is_available():
        return

    if not dist.is_initialized():
        return

    dist.destroy_process_group()