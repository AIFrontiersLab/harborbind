"""Concept-specific components. Each one specialises a stage role with its own
configuration, validation, metrics, and errors."""

from qlora_memory_lab.components.activation_checkpointing import adapter as _activation_checkpointing
from qlora_memory_lab.components.double_quantization import adapter as _double_quantization
from qlora_memory_lab.components.low_rank_adapters import adapter as _low_rank_adapters
from qlora_memory_lab.components.nf4_quantization import adapter as _nf4_quantization
from qlora_memory_lab.components.paged_optimizers import adapter as _paged_optimizers
from qlora_memory_lab.components.ranking_cache import adapter as _ranking_cache

COMPONENT_FACTORIES = {
    "nf4_quantization": (_nf4_quantization.ROLE, _nf4_quantization.build),
    "double_quantization": (_double_quantization.ROLE, _double_quantization.build),
    "low_rank_adapters": (_low_rank_adapters.ROLE, _low_rank_adapters.build),
    "paged_optimizers": (_paged_optimizers.ROLE, _paged_optimizers.build),
    "activation_checkpointing": (_activation_checkpointing.ROLE, _activation_checkpointing.build),
    "ranking_cache": (_ranking_cache.ROLE, _ranking_cache.build),
}
