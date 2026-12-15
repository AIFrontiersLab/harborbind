"""Static configuration for the NF4 Quantization component."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Nf4QuantizationConfig:
    name: str = "nf4_quantization"
    display_name: str = 'NF4 Quantization'
    role: str = "score"
    interface: str = 'process(ctx) -> None'
    responsibility: str = 'Base model weights are quantized to 4-bit NormalFloat (NF4) format to reduce memory footprint by ~50% compared to 16-bit, while preserving model fidelity better than standard INT4.'
    max_input_candidates: int = 10_000
    may_introduce_ids: bool = False
    enforce_sorted_output: bool = True


CONFIG = Nf4QuantizationConfig()
