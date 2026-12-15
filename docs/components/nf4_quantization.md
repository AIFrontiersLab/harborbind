# NF4 Quantization

Base model weights are quantized to 4-bit NormalFloat (NF4) format to reduce memory footprint by ~50% compared to 16-bit, while preserving model fidelity better than standard INT4.

| Property | Value |
|---|---|
| Stage | `nf4_quantization` |
| Role | `score` |
| Interface | `process(ctx) -> None` |
| Critical | no |
| Source | `src/qlora_memory_lab/components/nf4_quantization/` |
| Tests | `tests/unit/components/test_component_nf4_quantization.py` |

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

- `component_nf4_quantization_runs_total`
- `component_nf4_quantization_candidates_out` (histogram)
- `component_nf4_quantization_removed_total`
