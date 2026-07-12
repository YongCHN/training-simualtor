from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import json


@dataclass(frozen=True)
class ModelSpec:
    name: str
    num_layers: int
    hidden_size: int
    num_attention_heads: int
    num_key_value_heads: int
    vocab_size: int
    intermediate_size: int
    max_position_embeddings: int
    head_dim: int
    num_experts: int = 0
    num_experts_per_tok: int = 0
    moe_intermediate_size: int = 0
    first_k_dense_replace: int = 0
    shared_expert_intermediate_size: int = 0

    @property
    def is_moe(self) -> bool:
        return self.num_experts > 0 and self.num_experts_per_tok > 0

    @classmethod
    def from_hf_config(cls, path: str | Path) -> "ModelSpec":
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8") as f:
            data = json.load(f)

        return cls(
            name=data.get("_name_or_path") or config_path.stem,
            num_layers=int(data["num_hidden_layers"]),
            hidden_size=int(data["hidden_size"]),
            num_attention_heads=int(data["num_attention_heads"]),
            num_key_value_heads=int(data.get("num_key_value_heads", data["num_attention_heads"])),
            vocab_size=int(data["vocab_size"]),
            intermediate_size=int(data.get("intermediate_size", 0)),
            max_position_embeddings=int(data.get("max_position_embeddings", 0)),
            head_dim=int(data.get("head_dim", data["hidden_size"] // data["num_attention_heads"])),
            num_experts=int(data.get("num_experts", 0)),
            num_experts_per_tok=int(data.get("num_experts_per_tok", data.get("moe_router_topk", 0))),
            moe_intermediate_size=int(data.get("moe_intermediate_size", 0)),
            first_k_dense_replace=int(data.get("first_k_dense_replace", 0)),
            shared_expert_intermediate_size=int(data.get("shared_expert_intermediate_size", 0)),
        )

    def dense_layer_count(self) -> int:
        return min(self.first_k_dense_replace, self.num_layers) if self.is_moe else self.num_layers

    def moe_layer_count(self) -> int:
        return max(0, self.num_layers - self.dense_layer_count()) if self.is_moe else 0
