# Components (C4 level 3)

| # | Stage | Role | Critical | Source |
|---|---|---|---|---|
| 1 | `intake` (Intake) | `ingest` | yes | built-in |
| 2 | `corpus_retrieval` (Corpus Retrieval) | `retrieve` | no | built-in |
| 3 | `double_quantization` (Double Quantization) | `enrich` | no | [component](../components/double_quantization.md) |
| 4 | `paged_optimizers` (Paged Optimizers) | `enrich` | no | [component](../components/paged_optimizers.md) |
| 5 | `activation_checkpointing` (Activation Checkpointing) | `enrich` | no | [component](../components/activation_checkpointing.md) |
| 6 | `ranking_cache` (Ranking Cache) | `cache` | no | [component](../components/ranking_cache.md) |
| 7 | `nf4_quantization` (NF4 Quantization) | `score` | no | [component](../components/nf4_quantization.md) |
| 8 | `low_rank_adapters` (Low-Rank Adapters) | `score` | no | [component](../components/low_rank_adapters.md) |
| 9 | `graceful_fallback` (Graceful Fallback) | `fallback` | no | built-in |
| 10 | `access_policy` (Access Policy) | `policy` | yes | built-in |
| 11 | `answer_assembly` (Answer Assembly) | `answer` | yes | built-in |

Each concept component follows the same internal layout so reviewers can navigate
any of them blind: `config.py`, `port.py`, `service.py`, `validators.py`, `models.py`,
`metrics.py`, `errors.py`, `adapter.py`.
