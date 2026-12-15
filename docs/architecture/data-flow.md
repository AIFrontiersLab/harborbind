# Data flow

1. Input Text -> Tokenizer
2. Tokens -> Quantized Base Model (Forward Pass)
3. Hidden States -> LoRA Adapters (Forward Pass)
4. Output Logits -> Loss Calculation
5. Loss -> Backward Pass (Gradients computed only for LoRA weights)
6. Gradients -> Paged Optimizer (Update LoRA weights)
7. Optimizer States -> Swapped between GPU/CPU as needed

```mermaid
flowchart LR
    client([Client]) --> api[HTTP / CLI adapter]
    api --> bus[[Message bus]]
    bus --> orch{{Orchestrator}}
    orch --> s0["Intake<br/><i>ingest</i>"]
    s0 --> s1["Corpus Retrieval<br/><i>retrieve</i>"]
    s1 --> s2["Double Quantization<br/><i>enrich</i>"]
    s2 --> s3["Paged Optimizers<br/><i>enrich</i>"]
    s3 --> s4["Activation Checkpointing<br/><i>enrich</i>"]
    s4 --> s5["Ranking Cache<br/><i>cache</i>"]
    s5 --> s6["NF4 Quantization<br/><i>score</i>"]
    s6 --> s7["Low-Rank Adapters<br/><i>score</i>"]
    s7 --> s8["Graceful Fallback<br/><i>fallback</i>"]
    s8 --> s9["Access Policy<br/><i>policy</i>"]
    s9 --> s10["Answer Assembly<br/><i>answer</i>"]
    s10 --> out([Outcome: answer or abstain])
    orch -.-> obs[(Metrics / traces / audit)]
    orch -.-> store[(Run repository)]
```

The `PipelineContext` is the only mutable object in a run. Stages read the request,
mutate candidates, and append decisions. Nothing else carries run state.
