"""Pre- and post-conditions for Double Quantization.

Violations are defects, not transient faults, so they are raised as
non-retryable errors and surface as a degraded (or failed, if critical) stage.
"""

from __future__ import annotations

from qlora_memory_lab.components.double_quantization.config import DoubleQuantizationConfig
from qlora_memory_lab.components.double_quantization.errors import DoubleQuantizationContractViolation
from qlora_memory_lab.components.double_quantization.models import DoubleQuantizationInput


def validate_input(ctx, config: DoubleQuantizationConfig) -> None:
    if len(ctx.candidates) > config.max_input_candidates:
        raise DoubleQuantizationContractViolation(
            "too many candidates for double_quantization",
            details={"limit": config.max_input_candidates, "received": len(ctx.candidates)},
        )


def validate_output(ctx, before: DoubleQuantizationInput, config: DoubleQuantizationConfig) -> None:
    ids = [c.doc_id for c in ctx.candidates]
    if len(ids) != len(set(ids)):
        raise DoubleQuantizationContractViolation("duplicate candidate ids after double_quantization")
    if not config.may_introduce_ids:
        unexpected = set(ids) - set(before.candidate_ids)
        if unexpected:
            raise DoubleQuantizationContractViolation(
                "double_quantization introduced unknown candidates", details={"ids": sorted(unexpected)}
            )
    if config.enforce_sorted_output and not ctx.cache_hit:
        scores = [c.score for c in ctx.candidates]
        if scores != sorted(scores, reverse=True):
            raise DoubleQuantizationContractViolation("double_quantization produced an unsorted ranking")
