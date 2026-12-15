"""Paged Optimizers.

Utilize a paged optimizer (e.g., PagedAdamW32bit) that stores optimizer states in CPU memory and swaps them to GPU only when needed, preventing OOM errors during large batch processing.
"""

from qlora_memory_lab.components.paged_optimizers.adapter import ROLE, build
from qlora_memory_lab.components.paged_optimizers.config import CONFIG, PagedOptimizersConfig
from qlora_memory_lab.components.paged_optimizers.errors import PagedOptimizersError
from qlora_memory_lab.components.paged_optimizers.service import PagedOptimizersService

__all__ = ["CONFIG", "ROLE", "build", "PagedOptimizersConfig", "PagedOptimizersError", "PagedOptimizersService"]
