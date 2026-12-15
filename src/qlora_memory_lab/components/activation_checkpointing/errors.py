"""Errors raised by Activation Checkpointing. They are ``StageError`` subclasses so the
orchestrator applies its standard retry, breaker, and fallback semantics."""

from __future__ import annotations

from qlora_memory_lab.kernel.errors import StageError


class ActivationCheckpointingError(StageError):
    code = "activation_checkpointing_error"

    def __init__(self, message: str, *, retryable: bool = False, details: dict | None = None) -> None:
        super().__init__("activation_checkpointing", message, retryable=retryable, details=details)


class ActivationCheckpointingContractViolation(ActivationCheckpointingError):
    code = "activation_checkpointing_contract_violation"
