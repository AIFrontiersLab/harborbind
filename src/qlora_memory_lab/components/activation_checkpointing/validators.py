"""Pre- and post-conditions for Activation Checkpointing.

Violations are defects, not transient faults, so they are raised as
non-retryable errors and surface as a degraded (or failed, if critical) stage.
"""

from __future__ import annotations

from qlora_memory_lab.components.activation_checkpointing.config import ActivationCheckpointingConfig
from qlora_memory_lab.components.activation_checkpointing.errors import ActivationCheckpointingContractViolation
from qlora_memory_lab.components.activation_checkpointing.models import ActivationCheckpointingInput


def validate_input(ctx, config: ActivationCheckpointingConfig) -> None:
    if len(ctx.candidates) > config.max_input_candidates:
        raise ActivationCheckpointingContractViolation(
            "too many candidates for activation_checkpointing",
            details={"limit": config.max_input_candidates, "received": len(ctx.candidates)},
        )


def validate_output(ctx, before: ActivationCheckpointingInput, config: ActivationCheckpointingConfig) -> None:
    ids = [c.doc_id for c in ctx.candidates]
    if len(ids) != len(set(ids)):
        raise ActivationCheckpointingContractViolation("duplicate candidate ids after activation_checkpointing")
    if not config.may_introduce_ids:
        unexpected = set(ids) - set(before.candidate_ids)
        if unexpected:
            raise ActivationCheckpointingContractViolation(
                "activation_checkpointing introduced unknown candidates", details={"ids": sorted(unexpected)}
            )
    if config.enforce_sorted_output and not ctx.cache_hit:
        scores = [c.score for c in ctx.candidates]
        if scores != sorted(scores, reverse=True):
            raise ActivationCheckpointingContractViolation("activation_checkpointing produced an unsorted ranking")
