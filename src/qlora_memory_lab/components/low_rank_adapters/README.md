# Low-Rank Adapters

Freeze the quantized base model weights. Inject trainable low-rank decomposition matrices (A and B) into attention layers. Only these small matrices are updated during backpropagation.

| Property | Value |
|---|---|
| Stage name | `low_rank_adapters` |
| Role | `score` |
| Interface | `process(ctx) -> None` |
| Critical | No. A failure degrades the run and downstream fallback restores a safe ordering. |
| Origin | architecture specification |

## Files

| File | Purpose |
|---|---|
| `config.py` | Frozen configuration dataclass and defaults |
| `service.py` | `LowRankAdaptersService` (role strategy plus contract checks) and metric recording |
| `validators.py` | Pre/post conditions (bounded input, no duplicate or unknown ids, ordering) |
| `models.py` | Input snapshot and per-run report |
| `errors.py` | Component error types (all `StageError` subclasses) |
| `adapter.py` | Port protocol and the factory registered in the stage registry |

## Behaviour

Blends upstream prior scores with query-aware relevance and reorders candidates.

See also [`docs/components/low_rank_adapters.md`](../../../../docs/components/low_rank_adapters.md).
