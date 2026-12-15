# NF4 Quantization

Base model weights are quantized to 4-bit NormalFloat (NF4) format to reduce memory footprint by ~50% compared to 16-bit, while preserving model fidelity better than standard INT4.

| Property | Value |
|---|---|
| Stage name | `nf4_quantization` |
| Role | `score` |
| Interface | `process(ctx) -> None` |
| Critical | No. A failure degrades the run and downstream fallback restores a safe ordering. |
| Origin | architecture specification |

## Files

| File | Purpose |
|---|---|
| `config.py` | Frozen configuration dataclass and defaults |
| `service.py` | `Nf4QuantizationService` (role strategy plus contract checks) and metric recording |
| `validators.py` | Pre/post conditions (bounded input, no duplicate or unknown ids, ordering) |
| `models.py` | Input snapshot and per-run report |
| `errors.py` | Component error types (all `StageError` subclasses) |
| `adapter.py` | Port protocol and the factory registered in the stage registry |

## Behaviour

Blends upstream prior scores with query-aware relevance and reorders candidates.

See also [`docs/components/nf4_quantization.md`](../../../../docs/components/nf4_quantization.md).
