# Double Quantization

Quantization constants themselves are quantized to 8-bit to further reduce memory overhead associated with storing quantization parameters.

| Property | Value |
|---|---|
| Stage | `double_quantization` |
| Role | `enrich` |
| Interface | `process(ctx) -> None` |
| Critical | no |
| Source | `src/qlora_memory_lab/components/double_quantization/` |
| Tests | `tests/unit/components/test_component_double_quantization.py` |

## Behaviour

Annotates candidates with structural features and collapses exact duplicates.

## Contract

- Input is bounded by `max_input_candidates`.
- Output contains no duplicate ids.
- Never introduces candidate ids that were not in its input.
- Ordering is preserved or intentionally changed per role.

## On failure

Run degrades; candidates continue without annotations.

## Metrics

- `component_double_quantization_runs_total`
- `component_double_quantization_candidates_out` (histogram)
- `component_double_quantization_removed_total`
