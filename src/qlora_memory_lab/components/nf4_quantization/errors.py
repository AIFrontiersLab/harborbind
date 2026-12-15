"""Errors raised by NF4 Quantization. They are ``StageError`` subclasses so the
orchestrator applies its standard retry, breaker, and fallback semantics."""

from __future__ import annotations

from qlora_memory_lab.kernel.errors import StageError


class Nf4QuantizationError(StageError):
    code = "nf4_quantization_error"

    def __init__(self, message: str, *, retryable: bool = False, details: dict | None = None) -> None:
        super().__init__("nf4_quantization", message, retryable=retryable, details=details)


class Nf4QuantizationContractViolation(Nf4QuantizationError):
    code = "nf4_quantization_contract_violation"
