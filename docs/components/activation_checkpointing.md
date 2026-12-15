# Activation Checkpointing

Trade compute for memory by recomputing activations during the backward pass instead of storing them, further reducing GPU VRAM usage.

| Property | Value |
|---|---|
| Stage | `activation_checkpointing` |
| Role | `enrich` |
| Interface | `process(ctx) -> None` |
| Critical | no |
| Source | `src/qlora_memory_lab/components/activation_checkpointing/` |
| Tests | `tests/unit/components/test_component_activation_checkpointing.py` |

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

- `component_activation_checkpointing_runs_total`
- `component_activation_checkpointing_candidates_out` (histogram)
- `component_activation_checkpointing_removed_total`
