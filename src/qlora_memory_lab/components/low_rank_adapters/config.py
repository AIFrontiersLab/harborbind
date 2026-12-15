"""Static configuration for the Low-Rank Adapters component."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class LowRankAdaptersConfig:
    name: str = "low_rank_adapters"
    display_name: str = 'Low-Rank Adapters'
    role: str = "score"
    interface: str = 'process(ctx) -> None'
    responsibility: str = 'Freeze the quantized base model weights. Inject trainable low-rank decomposition matrices (A and B) into attention layers. Only these small matrices are updated during backpropagation.'
    max_input_candidates: int = 10_000
    may_introduce_ids: bool = False
    enforce_sorted_output: bool = True


CONFIG = LowRankAdaptersConfig()
