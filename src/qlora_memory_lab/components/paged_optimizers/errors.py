"""Errors raised by Paged Optimizers. They are ``StageError`` subclasses so the
orchestrator applies its standard retry, breaker, and fallback semantics."""

from __future__ import annotations

from qlora_memory_lab.kernel.errors import StageError


class PagedOptimizersError(StageError):
    code = "paged_optimizers_error"

    def __init__(self, message: str, *, retryable: bool = False, details: dict | None = None) -> None:
        super().__init__("paged_optimizers", message, retryable=retryable, details=details)


class PagedOptimizersContractViolation(PagedOptimizersError):
    code = "paged_optimizers_contract_violation"
