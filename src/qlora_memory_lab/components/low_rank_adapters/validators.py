"""Pre- and post-conditions for Low-Rank Adapters.

Violations are defects, not transient faults, so they are raised as
non-retryable errors and surface as a degraded (or failed, if critical) stage.
"""

from __future__ import annotations

from qlora_memory_lab.components.low_rank_adapters.config import LowRankAdaptersConfig
from qlora_memory_lab.components.low_rank_adapters.errors import LowRankAdaptersContractViolation
from qlora_memory_lab.components.low_rank_adapters.models import LowRankAdaptersInput


def validate_input(ctx, config: LowRankAdaptersConfig) -> None:
    if len(ctx.candidates) > config.max_input_candidates:
        raise LowRankAdaptersContractViolation(
            "too many candidates for low_rank_adapters",
            details={"limit": config.max_input_candidates, "received": len(ctx.candidates)},
        )


def validate_output(ctx, before: LowRankAdaptersInput, config: LowRankAdaptersConfig) -> None:
    ids = [c.doc_id for c in ctx.candidates]
    if len(ids) != len(set(ids)):
        raise LowRankAdaptersContractViolation("duplicate candidate ids after low_rank_adapters")
    if not config.may_introduce_ids:
        unexpected = set(ids) - set(before.candidate_ids)
        if unexpected:
            raise LowRankAdaptersContractViolation(
                "low_rank_adapters introduced unknown candidates", details={"ids": sorted(unexpected)}
            )
    if config.enforce_sorted_output and not ctx.cache_hit:
        scores = [c.score for c in ctx.candidates]
        if scores != sorted(scores, reverse=True):
            raise LowRankAdaptersContractViolation("low_rank_adapters produced an unsorted ranking")
