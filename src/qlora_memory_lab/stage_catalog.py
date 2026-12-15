"""Stage catalog for QLoRA Memory Lab.

Declares the default stage order and registers every built-in and component stage
with the plugin registry. Imports of stage classes are deferred so configuration
modules can read ``DEFAULT_STAGE_ORDER`` without import cycles.
"""

from __future__ import annotations

DEFAULT_STAGE_ORDER = [
    "intake",
    "corpus_retrieval",
    "double_quantization",
    "paged_optimizers",
    "activation_checkpointing",
    "ranking_cache",
    "nf4_quantization",
    "low_rank_adapters",
    "graceful_fallback",
    "access_policy",
    "answer_assembly",
]

BUILTINS = {
    "intake": "ingest",
    "corpus_retrieval": "retrieve",
    "relevance_scoring": "score",
    "access_policy": "policy",
    "graceful_fallback": "fallback",
    "answer_assembly": "answer",
}

COMPONENTS = [
    {"name": 'NF4 Quantization', "slug": "nf4_quantization", "role": "score", "origin": "spec"},
    {"name": 'Double Quantization', "slug": "double_quantization", "role": "enrich", "origin": "spec"},
    {"name": 'Low-Rank Adapters', "slug": "low_rank_adapters", "role": "score", "origin": "spec"},
    {"name": 'Paged Optimizers', "slug": "paged_optimizers", "role": "enrich", "origin": "spec"},
    {"name": 'Activation Checkpointing', "slug": "activation_checkpointing", "role": "enrich", "origin": "spec"},
    {"name": 'Ranking Cache', "slug": "ranking_cache", "role": "cache", "origin": "padded"},
]


def register_all(registry) -> None:
    from qlora_memory_lab.components import COMPONENT_FACTORIES
    from qlora_memory_lab.stages import ROLE_CLASSES

    for name, role in BUILTINS.items():
        cls = ROLE_CLASSES[role]
        registry.register(name, role, lambda services, cls=cls, name=name: cls(name, services), source="builtin")
    for name, (role, factory) in COMPONENT_FACTORIES.items():
        registry.register(name, role, factory, source="component")
