"""Pre- and post-conditions for Paged Optimizers.

Violations are defects, not transient faults, so they are raised as
non-retryable errors and surface as a degraded (or failed, if critical) stage.
"""

from __future__ import annotations

from qlora_memory_lab.components.paged_optimizers.config import PagedOptimizersConfig
from qlora_memory_lab.components.paged_optimizers.errors import PagedOptimizersContractViolation
from qlora_memory_lab.components.paged_optimizers.models import PagedOptimizersInput


def validate_input(ctx, config: PagedOptimizersConfig) -> None:
    if len(ctx.candidates) > config.max_input_candidates:
        raise PagedOptimizersContractViolation(
            "too many candidates for paged_optimizers",
            details={"limit": config.max_input_candidates, "received": len(ctx.candidates)},
        )


def validate_output(ctx, before: PagedOptimizersInput, config: PagedOptimizersConfig) -> None:
    ids = [c.doc_id for c in ctx.candidates]
    if len(ids) != len(set(ids)):
        raise PagedOptimizersContractViolation("duplicate candidate ids after paged_optimizers")
    if not config.may_introduce_ids:
        unexpected = set(ids) - set(before.candidate_ids)
        if unexpected:
            raise PagedOptimizersContractViolation(
                "paged_optimizers introduced unknown candidates", details={"ids": sorted(unexpected)}
            )
    if config.enforce_sorted_output and not ctx.cache_hit:
        scores = [c.score for c in ctx.candidates]
        if scores != sorted(scores, reverse=True):
            raise PagedOptimizersContractViolation("paged_optimizers produced an unsorted ranking")
