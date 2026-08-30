import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F
class ColumnParallelLinear(nn.Module):
    def __init__(
            self,
            in_features: int,
            out_features: int,
            world_size: int,
            rank: int,
            bias: bool = True,
            gather_output: bool = True,
    ) -> None:
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.world_size = world_size
        self.rank = rank
        self.gather_output = gather_output
        assert out_features % world_size == 0
        self.out_per_rank = out_features // world_size

        self.weight = nn.Parameter(torch.empty(self.out_per_rank, in_features))

        self.use_bias = bias
        self.bias = (
            nn.Parameter(torch.empty(self.out_per_rank))
            if bias else None
        )
    def load_weight_shard(
        self,
        full_weight: torch.Tensor,
        full_bias: torch.Tensor | None = None,
    )-> None:
        start = self.rank * self.out_per_rank
        end = start + self.out_per_rank

        with torch.no_grad():
            self.weight.copy_(full_weight[start:end, :])
        
        if self.bias is not None and full_bias is not None: 
            with torch.no_grad():
                self.bias.copy_(full_bias[start:end])
    def forward(
        self,
        input: torch.Tensor,
    ) -> torch.Tensor:
        local_output = F.linear(input, self.weight, self.bias)

        if not self.gather_output or self.world_size == 1:
            return local_output

        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "Distributed process group is not initialized"
            )

        outputs = [
            torch.empty_like(local_output)  
            for _ in range(self.world_size)
        ]

        dist.all_gather(outputs, local_output)


        return torch.cat(outputs, dim=-1)

class RowParallelLinear(nn.Module):
    def __init__(
            self, 
            in_features: int, 
            out_features: int, 
            world_size: int,
            rank: int,
            bias=True,
            input_is_parallel=False,
            ):
        super().__init__()

        self.in_features = in_features
        self.out_features = out_features
        self.world_size = world_size
        self.rank = rank
        self.use_bias = bias
        self.input_is_parallel = input_is_parallel

        self.in_per_rank = in_features // world_size
        self.weight = nn.Parameter(torch.empty(out_features, self.in_per_rank))
        self.bias = (
            nn.Parameter(torch.empty(out_features))
            if bias
            else None
        )
    def load_weight_shard(
        self,
        full_weight: torch.Tensor,
        full_bias: torch.Tensor | None = None,
    )-> None:
        start = self.rank * self.in_per_rank
        end = start + self.in_per_rank

        with torch.no_grad():
            self.weight.copy_(full_weight[:, start:end])
        
        if self.bias is not None and full_bias is not None: 
            with torch.no_grad():
                self.bias.copy_(full_bias)
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.input_is_parallel:
            local_input = x
        else:
            start = self.rank * self.in_per_rank
            end = start + self.in_per_rank
            local_input = x[..., start:end]

        local_output = F.linear(local_input, self.weight, bias = None)
        

        if self.world_size > 1:
            if not dist.is_available() or not dist.is_initialized():
              raise RuntimeError(
                  "Distributed process group is not initialized"
              )

            dist.all_reduce(
              local_output,
              op=dist.ReduceOp.SUM,
           )

        if self.bias is not None:
            local_output = local_output + self.bias
        return local_output 
