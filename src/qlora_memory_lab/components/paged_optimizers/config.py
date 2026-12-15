"""Static configuration for the Paged Optimizers component."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class PagedOptimizersConfig:
    name: str = "paged_optimizers"
    display_name: str = 'Paged Optimizers'
    role: str = "enrich"
    interface: str = 'process(ctx) -> None'
    responsibility: str = 'Utilize a paged optimizer (e.g., PagedAdamW32bit) that stores optimizer states in CPU memory and swaps them to GPU only when needed, preventing OOM errors during large batch processing.'
    max_input_candidates: int = 10_000
    may_introduce_ids: bool = False
    enforce_sorted_output: bool = False


CONFIG = PagedOptimizersConfig()
