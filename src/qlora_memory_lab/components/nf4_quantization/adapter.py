"""Port and registry adapter for NF4 Quantization.

Interface from the architecture specification: ``process(ctx) -> None``
"""

from __future__ import annotations

from typing import Protocol

from qlora_memory_lab.components.nf4_quantization.config import CONFIG
from qlora_memory_lab.components.nf4_quantization.service import Nf4QuantizationService
from qlora_memory_lab.domain.models import PipelineContext

ROLE = CONFIG.role


class Nf4QuantizationPort(Protocol):
    """Contract the orchestrator relies on."""

    name: str
    role: str

    def process(self, ctx: PipelineContext) -> None: ...

    def describe(self) -> dict: ...


def build(services) -> Nf4QuantizationService:
    return Nf4QuantizationService(services)
