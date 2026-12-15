"""Pre- and post-conditions for NF4 Quantization.

Violations are defects, not transient faults, so they are raised as
non-retryable errors and surface as a degraded (or failed, if critical) stage.
"""

from __future__ import annotations

from qlora_memory_lab.components.nf4_quantization.config import Nf4QuantizationConfig
from qlora_memory_lab.components.nf4_quantization.errors import Nf4QuantizationContractViolation
from qlora_memory_lab.components.nf4_quantization.models import Nf4QuantizationInput


def validate_input(ctx, config: Nf4QuantizationConfig) -> None:
    if len(ctx.candidates) > config.max_input_candidates:
        raise Nf4QuantizationContractViolation(
            "too many candidates for nf4_quantization",
            details={"limit": config.max_input_candidates, "received": len(ctx.candidates)},
        )


def validate_output(ctx, before: Nf4QuantizationInput, config: Nf4QuantizationConfig) -> None:
    ids = [c.doc_id for c in ctx.candidates]
    if len(ids) != len(set(ids)):
        raise Nf4QuantizationContractViolation("duplicate candidate ids after nf4_quantization")
    if not config.may_introduce_ids:
        unexpected = set(ids) - set(before.candidate_ids)
        if unexpected:
            raise Nf4QuantizationContractViolation(
                "nf4_quantization introduced unknown candidates", details={"ids": sorted(unexpected)}
            )
    if config.enforce_sorted_output and not ctx.cache_hit:
        scores = [c.score for c in ctx.candidates]
        if scores != sorted(scores, reverse=True):
            raise Nf4QuantizationContractViolation("nf4_quantization produced an unsorted ranking")
