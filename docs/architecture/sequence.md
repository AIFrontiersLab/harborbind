# Request sequence

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant H as HTTP adapter
    participant B as Message bus
    participant O as Orchestrator
    participant S as Stages
    participant R as Run repository
    C->>H: POST /v1/runs
    H->>H: request id, rate limit, parse
    H->>B: RunPipeline
    B->>O: execute(request)
    O->>O: bulkhead slot, RUNNING
    O->>S: intake (breaker + retry + span)
    O->>S: corpus_retrieval (breaker + retry + span)
    O->>S: double_quantization (breaker + retry + span)
    O->>S: paged_optimizers (breaker + retry + span)
    O->>S: activation_checkpointing (breaker + retry + span)
    O->>S: ranking_cache (breaker + retry + span)
    O->>S: nf4_quantization (breaker + retry + span)
    O->>S: low_rank_adapters (breaker + retry + span)
    O->>S: graceful_fallback (breaker + retry + span)
    O->>S: access_policy (breaker + retry + span)
    O->>S: answer_assembly (breaker + retry + span)
    S-->>O: context mutated
    O->>O: COMPLETED / ABSTAINED / AWAITING_APPROVAL
    O-->>B: Outcome
    B->>R: commit RunRecord (unit of work)
    B-->>H: outcome dict
    H-->>C: 200 / 202 with envelope
```
