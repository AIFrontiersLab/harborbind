# Low-Rank Adapters

Freeze the quantized base model weights. Inject trainable low-rank decomposition matrices (A and B) into attention layers. Only these small matrices are updated during backpropagation.

| Property | Value |
|---|---|
| Stage | `low_rank_adapters` |
| Role | `score` |
| Interface | `process(ctx) -> None` |
| Critical | no |
| Source | `src/qlora_memory_lab/components/low_rank_adapters/` |
| Tests | `tests/unit/components/test_component_low_rank_adapters.py` |

## Behaviour

Blends upstream prior scores with query-aware relevance and reorders candidates.

## Contract

- Input is bounded by `max_input_candidates`.
- Output contains no duplicate ids.
- Never introduces candidate ids that were not in its input.
- Output is sorted by descending score.

## On failure

Run degrades; fallback restores upstream prior order.

## Metrics

- `component_low_rank_adapters_runs_total`
- `component_low_rank_adapters_candidates_out` (histogram)
- `component_low_rank_adapters_removed_total`
