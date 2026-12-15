"""Port and registry adapter for Paged Optimizers.

Interface from the architecture specification: ``process(ctx) -> None``
"""

from __future__ import annotations

from typing import Protocol

from qlora_memory_lab.components.paged_optimizers.config import CONFIG
from qlora_memory_lab.components.paged_optimizers.service import PagedOptimizersService
from qlora_memory_lab.domain.models import PipelineContext

ROLE = CONFIG.role


class PagedOptimizersPort(Protocol):
    """Contract the orchestrator relies on."""

    name: str
    role: str

    def process(self, ctx: PipelineContext) -> None: ...

    def describe(self) -> dict: ...


def build(services) -> PagedOptimizersService:
    return PagedOptimizersService(services)
