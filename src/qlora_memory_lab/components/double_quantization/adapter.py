"""Port and registry adapter for Double Quantization.

Interface from the architecture specification: ``process(ctx) -> None``
"""

from __future__ import annotations

from typing import Protocol

from qlora_memory_lab.components.double_quantization.config import CONFIG
from qlora_memory_lab.components.double_quantization.service import DoubleQuantizationService
from qlora_memory_lab.domain.models import PipelineContext

ROLE = CONFIG.role


class DoubleQuantizationPort(Protocol):
    """Contract the orchestrator relies on."""

    name: str
    role: str

    def process(self, ctx: PipelineContext) -> None: ...

    def describe(self) -> dict: ...


def build(services) -> DoubleQuantizationService:
    return DoubleQuantizationService(services)
