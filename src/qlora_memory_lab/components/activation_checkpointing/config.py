"""Static configuration for the Activation Checkpointing component."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ActivationCheckpointingConfig:
    name: str = "activation_checkpointing"
    display_name: str = 'Activation Checkpointing'
    role: str = "enrich"
    interface: str = 'process(ctx) -> None'
    responsibility: str = 'Trade compute for memory by recomputing activations during the backward pass instead of storing them, further reducing GPU VRAM usage.'
    max_input_candidates: int = 10_000
    may_introduce_ids: bool = False
    enforce_sorted_output: bool = False


CONFIG = ActivationCheckpointingConfig()
