"""Port and registry adapter for Low-Rank Adapters.

Interface from the architecture specification: ``process(ctx) -> None``
"""

from __future__ import annotations

from typing import Protocol

from qlora_memory_lab.components.low_rank_adapters.config import CONFIG
from qlora_memory_lab.components.low_rank_adapters.service import LowRankAdaptersService
from qlora_memory_lab.domain.models import PipelineContext

ROLE = CONFIG.role


class LowRankAdaptersPort(Protocol):
    """Contract the orchestrator relies on."""

    name: str
    role: str

    def process(self, ctx: PipelineContext) -> None: ...

    def describe(self) -> dict: ...


def build(services) -> LowRankAdaptersService:
    return LowRankAdaptersService(services)
