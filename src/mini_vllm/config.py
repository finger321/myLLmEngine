"""Model configuration abstractions.

The first implementation will adapt the relevant fields from a Hugging Face
Qwen3 configuration into a small project-owned configuration object.
"""

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class Qwen3ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rope_theta: float
    rms_norm_eps: float
    attention_bias: bool = False
    tie_word_embeddings: bool = False

    @classmethod
    def from_hf_config(cls, config: Any) -> "Qwen3ModelConfig":
        hidden_size = config.hidden_size
        num_attention_heads = config.num_attention_heads

        head_dim = getattr(config, "head_dim", None)
        if head_dim is None:
            head_dim = hidden_size // num_attention_heads

        rope_parameters = getattr(config, "rope_parameters", None)

        if isinstance(rope_parameters, dict):
            rope_theta = rope_parameters.get("rope_theta")
        else:
            rope_theta = None

        if rope_theta is None:
            rope_theta = getattr(config, "rope_theta", 10000.0)

        return cls(
            vocab_size=config.vocab_size,
            hidden_size=hidden_size,
            intermediate_size=config.intermediate_size,
            num_hidden_layers=config.num_hidden_layers,
            num_attention_heads=num_attention_heads,
            num_key_value_heads=config.num_key_value_heads,
            head_dim=head_dim,
            max_position_embeddings=config.max_position_embeddings,
            rope_theta=rope_theta,
            rms_norm_eps=config.rms_norm_eps,
            attention_bias=getattr(config, "attention_bias", False),
            tie_word_embeddings=getattr(
                config,
                "tie_word_embeddings",
                False,
            ),
        )

    def to_model_kwargs(self) -> dict[str, Any]:
        return {
        "vocab_size": self.vocab_size,
        "hidden_size": self.hidden_size,
        "intermediate_size": self.intermediate_size,
        "num_hidden_layers": self.num_hidden_layers,
        "num_attention_heads": self.num_attention_heads,
        "num_key_value_heads": self.num_key_value_heads,
        "head_dim": self.head_dim,
        "max_position_embeddings": self.max_position_embeddings,
        "rope_theta": self.rope_theta,
        "rms_norm_eps": self.rms_norm_eps,
        "bias": self.attention_bias,
        "tie_word_embeddings": self.tie_word_embeddings,
        }