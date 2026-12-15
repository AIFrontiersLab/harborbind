"""Port and registry adapter for Activation Checkpointing.

Interface from the architecture specification: ``process(ctx) -> None``
"""

from __future__ import annotations

from typing import Protocol

from qlora_memory_lab.components.activation_checkpointing.config import CONFIG
from qlora_memory_lab.components.activation_checkpointing.service import ActivationCheckpointingService
from qlora_memory_lab.domain.models import PipelineContext

ROLE = CONFIG.role


class ActivationCheckpointingPort(Protocol):
    """Contract the orchestrator relies on."""

    name: str
    role: str

    def process(self, ctx: PipelineContext) -> None: ...

    def describe(self) -> dict: ...


def build(services) -> ActivationCheckpointingService:
    return ActivationCheckpointingService(services)
