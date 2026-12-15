"""Errors raised by Double Quantization. They are ``StageError`` subclasses so the
orchestrator applies its standard retry, breaker, and fallback semantics."""

from __future__ import annotations

from qlora_memory_lab.kernel.errors import StageError


class DoubleQuantizationError(StageError):
    code = "double_quantization_error"

    def __init__(self, message: str, *, retryable: bool = False, details: dict | None = None) -> None:
        super().__init__("double_quantization", message, retryable=retryable, details=details)


class DoubleQuantizationContractViolation(DoubleQuantizationError):
    code = "double_quantization_contract_violation"
