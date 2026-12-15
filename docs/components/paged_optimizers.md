# Paged Optimizers

Utilize a paged optimizer (e.g., PagedAdamW32bit) that stores optimizer states in CPU memory and swaps them to GPU only when needed, preventing OOM errors during large batch processing.

| Property | Value |
|---|---|
| Stage | `paged_optimizers` |
| Role | `enrich` |
| Interface | `process(ctx) -> None` |
| Critical | no |
| Source | `src/qlora_memory_lab/components/paged_optimizers/` |
| Tests | `tests/unit/components/test_component_paged_optimizers.py` |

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

- `component_paged_optimizers_runs_total`
- `component_paged_optimizers_candidates_out` (histogram)
- `component_paged_optimizers_removed_total`
