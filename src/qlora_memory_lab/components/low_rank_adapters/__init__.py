"""Low-Rank Adapters.

Freeze the quantized base model weights. Inject trainable low-rank decomposition matrices (A and B) into attention layers. Only these small matrices are updated during backpropagation.
"""

from qlora_memory_lab.components.low_rank_adapters.adapter import ROLE, build
from qlora_memory_lab.components.low_rank_adapters.config import CONFIG, LowRankAdaptersConfig
from qlora_memory_lab.components.low_rank_adapters.errors import LowRankAdaptersError
from qlora_memory_lab.components.low_rank_adapters.service import LowRankAdaptersService

__all__ = ["CONFIG", "ROLE", "build", "LowRankAdaptersConfig", "LowRankAdaptersError", "LowRankAdaptersService"]
