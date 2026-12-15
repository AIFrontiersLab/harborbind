# QLoRA Memory Lab

QLoRA Memory Lab: Balancing Fine-tuning Quality and Memory Efficiency

[![CI](https://img.shields.io/badge/ci-pytest-blue)](.github/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![Dependencies](https://img.shields.io/badge/runtime%20deps-zero-brightgreen)
![Architecture](https://img.shields.io/badge/architecture-hexagonal-purple)

This repository implements **QLoRA Memory Lab** as **Hexagonal pipeline with pluggable stages**. The concept path centres on **NF4 Quantization**, **Double Quantization**, **Low-Rank Adapters**, **Paged Optimizers**, and **Activation Checkpointing**. In this design, scoring and ordering stay behind swappable ports, and candidates can be annotated without coupling to infrastructure. The runtime uses only the Python standard library, so every behaviour in this README can be run and tested on a laptop in seconds.

## Contents

- [Why this exists](#why-this-exists)
- [Architecture at a glance](#architecture-at-a-glance)
- [Pipeline stages](#pipeline-stages)
- [Components](#components)
- [Quick start](#quick-start)
- [HTTP API](#http-api)
- [Configuration](#configuration)
- [Governance model](#governance-model)
- [Resilience model](#resilience-model)
- [Observability](#observability)
- [Design trade-offs](#design-trade-offs)
- [Failure modes](#failure-modes)
- [Project layout](#project-layout)
- [Testing strategy](#testing-strategy)
- [Extending the pipeline](#extending-the-pipeline)
- [Deployment](#deployment)
- [Design integrity](#design-integrity)
- [Limitations](#limitations)

## Why this exists

Fine-tuning Large Language Models (LLMs) requires significant GPU memory, often exceeding the capacity of consumer-grade hardware (e.g., single 48GB GPU). The challenge is to maintain fine-tuning quality while minimizing memory consumption through efficient architectural choices.

QLoRA proves that high-quality fine-tuning of Large Language Models is no longer exclusive to data centers. By strategically combining quantization (NF4), low-rank adaptation (LoRA), and memory-aware optimization (Paged Optimizers), developers can achieve near-full-finetuning performance on consumer-grade hardware. This democratizes access to AI customization, enabling rapid iteration and deployment in resource-constrained environments.

Most write-ups of Hexagonal pipeline with pluggable stages stop at a box diagram. This repository goes further: every box is a module, every arrow is a port, and every failure mode named in the design has a test that injects it.

## Architecture at a glance

**QLoRA Memory Lab** follows **Hexagonal pipeline with pluggable stages**.

Concept components and how they collaborate:

- **NF4 Quantization** (`score`): Base model weights are quantized to 4-bit NormalFloat (NF4) format to reduce memory footprint by ~50% compared to 16-bit, while preserving model fidelity better than standard INT4.

- **Double Quantization** (`enrich`): Quantization constants themselves are quantized to 8-bit to further reduce memory overhead associated with storing quantization parameters.

- **Low-Rank Adapters** (`score`): Freeze the quantized base model weights. Inject trainable low-rank decomposition matrices (A and B) into attention layers. Only these small matrices are updated during backpropagation.

- **Paged Optimizers** (`enrich`): Utilize a paged optimizer (e.g., PagedAdamW32bit) that stores optimizer states in CPU memory and swaps them to GPU only when needed, preventing OOM errors during large batch processing.

- **Activation Checkpointing** (`enrich`): Trade compute for memory by recomputing activations during the backward pass instead of storing them, further reducing GPU VRAM usage.

The service is hexagonal: inbound adapters (HTTP, CLI) drive an application bus; domain rules and stage strategies sit inside; outbound adapters implement ports for persistence, corpus access, caching, events, and audit. Only `container.py` wires concrete classes.

```mermaid
flowchart TB
    subgraph Inbound[Inbound adapters]
        http[WSGI HTTP API]
        cli[CLI]
    end
    subgraph Application
        bus[Message bus] --> handlers[Use-case handlers]
        handlers --> orch[Orchestrator]
        handlers --> uow[Unit of work]
    end
    subgraph Core[Domain + stages]
        stages[Stage strategies] --> domain[Domain model and rules]
        components[Concept components] --> stages
    end
    subgraph CrossCutting[Cross-cutting]
        res[Resilience]
        gov[Governance]
        obs[Observability]
        wf[Workflows]
    end
    subgraph Outbound[Outbound adapters]
        repo[Run repositories]
        corpus[Corpus]
        cache[TTL cache]
        events[Event bus]
        audit[Audit sinks]
    end
    http --> bus
    cli --> bus
    orch --> stages
    orch --> res
    orch --> obs
    orch --> wf
    stages --> gov
    stages -. ports .-> Outbound
    uow -. ports .-> repo
```

### Request flow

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

### Data flow

1. Input Text -> Tokenizer
2. Tokens -> Quantized Base Model (Forward Pass)
3. Hidden States -> LoRA Adapters (Forward Pass)
4. Output Logits -> Loss Calculation
5. Loss -> Backward Pass (Gradients computed only for LoRA weights)
6. Gradients -> Paged Optimizer (Update LoRA weights)
7. Optimizer States -> Swapped between GPU/CPU as needed

## Pipeline stages

For **QLoRA Memory Lab**, the default stage order is `intake`, `corpus_retrieval`, `double_quantization`, `paged_optimizers`, `activation_checkpointing`, `ranking_cache`, `nf4_quantization`, `low_rank_adapters`, `graceful_fallback`, `access_policy`, and `answer_assembly`. Stages are ordered by role so ingest comes first, policy and budget gates sit before release, and answer assembly is last. Override the topology with `pipeline.stages` in any profile or `QLORA_MEMORY_LAB_PIPELINE__STAGES`.

| # | Stage | Role | Critical | Source |
|---|---|---|---|---|
| 1 | `intake` (Intake) | `ingest` | yes | built-in |
| 2 | `corpus_retrieval` (Corpus Retrieval) | `retrieve` | no | built-in |
| 3 | `double_quantization` (Double Quantization) | `enrich` | no | [component](docs/components/double_quantization.md) |
| 4 | `paged_optimizers` (Paged Optimizers) | `enrich` | no | [component](docs/components/paged_optimizers.md) |
| 5 | `activation_checkpointing` (Activation Checkpointing) | `enrich` | no | [component](docs/components/activation_checkpointing.md) |
| 6 | `ranking_cache` (Ranking Cache) | `cache` | no | [component](docs/components/ranking_cache.md) |
| 7 | `nf4_quantization` (NF4 Quantization) | `score` | no | [component](docs/components/nf4_quantization.md) |
| 8 | `low_rank_adapters` (Low-Rank Adapters) | `score` | no | [component](docs/components/low_rank_adapters.md) |
| 9 | `graceful_fallback` (Graceful Fallback) | `fallback` | no | built-in |
| 10 | `access_policy` (Access Policy) | `policy` | yes | built-in |
| 11 | `answer_assembly` (Answer Assembly) | `answer` | yes | built-in |

## Components

| Component | Role | Responsibility |
|---|---|---|
| [NF4 Quantization](docs/components/nf4_quantization.md) | `score` | Base model weights are quantized to 4-bit NormalFloat (NF4) format to reduce memory footprint by ~50% compared to 16-bit, while preserving model fidelity better than standard INT4. |
| [Double Quantization](docs/components/double_quantization.md) | `enrich` | Quantization constants themselves are quantized to 8-bit to further reduce memory overhead associated with storing quantization parameters. |
| [Low-Rank Adapters](docs/components/low_rank_adapters.md) | `score` | Freeze the quantized base model weights. Inject trainable low-rank decomposition matrices (A and B) into attention layers. Only these small matrices are updated during backpropagation. |
| [Paged Optimizers](docs/components/paged_optimizers.md) | `enrich` | Utilize a paged optimizer (e.g., PagedAdamW32bit) that stores optimizer states in CPU memory and swaps them to GPU only when needed, preventing OOM errors during large batch processing. |
| [Activation Checkpointing](docs/components/activation_checkpointing.md) | `enrich` | Trade compute for memory by recomputing activations during the backward pass instead of storing them, further reducing GPU VRAM usage. |
| [Ranking Cache](docs/components/ranking_cache.md) | `cache` | Short-circuits repeated identical requests with a TTL-bounded ranking cache keyed by principal. |

Concept modules for **QLoRA Memory Lab** live under `src/qlora_memory_lab/components/` (`nf4_quantization/`, `double_quantization/`, `low_rank_adapters/`, `paged_optimizers/`, and `activation_checkpointing/`). Each folder owns its config, port, service, validators, models, metrics, errors, and registry adapter.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
make test
python -m qlora_memory_lab describe
python -m qlora_memory_lab run examples/requests/governed_query.json
python -m qlora_memory_lab serve --port 8080
```

Library use for **QLoRA Memory Lab**:

```python
from qlora_memory_lab import build_container
from qlora_memory_lab.application.commands import RunPipeline

container = build_container()
outcome = container.bus.handle(RunPipeline(request={
    "query": 'How does QLoRA Memory Lab address: Measure fine-tuning quality and memory trade-offs?',
    "principal": {"subject": "alice", "roles": ["reader"], "groups": ["eng"]},
    "candidates": [{"doc_id": "a", "text": 'Measure fine-tuning quality and memory trade-offs.', "score": 0.8}],
}))
print(outcome["status"], outcome.get("answer"))
```

## HTTP API

| Method | Path | Purpose |
|---|---|---|
| GET | `/healthz` | Liveness for **QLoRA Memory Lab** |
| GET | `/readyz` | Readiness (stages loaded, breakers closed, hooks healthy) |
| GET | `/metrics` | Prometheus exposition for this service |
| GET | `/v1/pipeline` | Stage topology for `qlora_memory_lab` |
| POST | `/v1/runs` | Execute a run of this pipeline |
| GET | `/v1/runs` | Recent run summaries |
| GET | `/v1/runs/{run_id}` | Full run record including checkpoints |

A run returns HTTP `200` when completed or abstained. Errors share one envelope: `{"error": {"code", "message", "details"}, "request_id"}`. Full reference: [docs/api/http.md](docs/api/http.md) and [docs/api/openapi.yaml](docs/api/openapi.yaml).

## Configuration

Configuration for **QLoRA Memory Lab** follows precedence: code defaults < TOML profile (`--config` or `QLORA_MEMORY_LAB_CONFIG`) < environment (`QLORA_MEMORY_LAB_<SECTION>__<KEY>`). Unknown keys are rejected at startup.

Knobs that matter most for this design: `QLORA_MEMORY_LAB_PIPELINE__TOP_K`, `QLORA_MEMORY_LAB_CACHE__ENABLED`, and `QLORA_MEMORY_LAB_GOVERNANCE__REDACT_PII`.

```bash
QLORA_MEMORY_LAB_PIPELINE__TOP_K=5 QLORA_MEMORY_LAB_CACHE__ENABLED=false python -m qlora_memory_lab config
```

Profiles: [`config/default.toml`](config/default.toml), `development.toml`, `production.toml`, `test.toml`. Reference: [docs/api/configuration.md](docs/api/configuration.md).

## Governance model

Governance for **QLoRA Memory Lab** is enforced by the stages in this pipeline (`policy`).

- **Operation authorization:** callers need `run:create` before they can drive **QLoRA Memory Lab**.
- **Fail-closed access policy:** tenant, clearance, and ACL checks deny by default; if the policy stage fails, no candidate survives.
- **PII redaction:** e-mail, phone, SSN, and card numbers are redacted before text reaches answer assembly in **QLoRA Memory Lab**.
- **Evidence-backed release:** answer assembly abstains when surviving evidence is insufficient for **QLoRA Memory Lab**.

Details: [docs/architecture/governance.md](docs/architecture/governance.md), [docs/architecture/security.md](docs/architecture/security.md).

## Resilience model

**QLoRA Memory Lab** treats `intake`, `access_policy`, and `answer_assembly` as critical (failure stops or fails closed). Non-critical stages such as `corpus_retrieval`, `double_quantization`, `paged_optimizers`, `activation_checkpointing`, and `ranking_cache` degrade and continue when possible.

| Mechanism | Scope | Behaviour for this service |
|---|---|---|
| Circuit breaker | per stage | closed → open after N failures → half-open after reset |
| Retry | per stage call | exponential backoff, retryable errors only |
| Deadline | per stage | overruns are flagged in events and metrics |
| Bulkhead | per process | rejects work beyond the in-flight limit |
| Rate limiter | per tenant | token bucket on mutating HTTP calls |
| Fallback | pipeline | restores prior-score order when a non-critical stage degrades |

```mermaid
stateDiagram-v2
    [*] --> closed
    closed --> open: failures >= threshold
    open --> half_open: reset timeout elapsed
    half_open --> closed: probe succeeds
    half_open --> open: probe fails
```

Details: [docs/architecture/resilience.md](docs/architecture/resilience.md).

## Observability

Observability is first-class for **QLoRA Memory Lab**:

- Structured JSON logs with run and request ids.
- In-process tracing with nested spans (`run` → `stage:<name>`).
- Prometheus metrics: `pipeline_runs_total`, `stage_executions_total`, `stage_duration_ms`, plus `component_nf4_quantization_runs_total`, `component_double_quantization_runs_total`, `component_low_rank_adapters_runs_total`, and `component_paged_optimizers_runs_total`.
- Per-stage checkpoints stored with every run record.
- Domain events on an internal bus (`run.started`, `run.completed`, `run.abstained`, `run.failed`, `stage.degraded`, and `candidate.denied`).

## Design trade-offs

See [docs/trade-offs.md](docs/trade-offs.md).

The structural decisions are recorded as ADRs in [docs/adr/](docs/adr/).

## Failure modes


Per-stage behaviour in this repository:
| Stage | Role | On failure |
|---|---|---|
| `intake` (Intake) | `ingest` | Run fails; the request never reaches retrieval. |
| `corpus_retrieval` (Corpus Retrieval) | `retrieve` | Run degrades; supplied candidates (if any) continue. |
| `double_quantization` (Double Quantization) | `enrich` | Run degrades; candidates continue without annotations. |
| `paged_optimizers` (Paged Optimizers) | `enrich` | Run degrades; candidates continue without annotations. |
| `activation_checkpointing` (Activation Checkpointing) | `enrich` | Run degrades; candidates continue without annotations. |
| `ranking_cache` (Ranking Cache) | `cache` | Run degrades; the request is treated as a cache miss. |
| `nf4_quantization` (NF4 Quantization) | `score` | Run degrades; fallback restores upstream prior order. |
| `low_rank_adapters` (Low-Rank Adapters) | `score` | Run degrades; fallback restores upstream prior order. |
| `graceful_fallback` (Graceful Fallback) | `fallback` | Run degrades; ordering from the last healthy stage is kept. |
| `access_policy` (Access Policy) | `policy` | Run fails closed: no candidates survive, the run abstains with `policy_unavailable`. |
| `answer_assembly` (Answer Assembly) | `answer` | Run fails with `stage_failure:<name>`. |

These behaviours are listed in [docs/failure-modes.md](docs/failure-modes.md) and exercised in `tests/integration/test_degradation.py`.

## Project layout

```text
src/qlora_memory_lab/
├── kernel/          # Result, errors, ids, clock, specification helpers
├── config/          # typed settings, TOML + env loader
├── domain/          # entities, policies, and invariants for QLoRA Memory Lab
├── ports/           # protocols the core needs
├── stages/          # role strategies used by this pipeline
├── components/      # concept components for QLoRA Memory Lab
│   ├── nf4_quantization/     # NF4 Quantization (score)
│   ├── double_quantization/     # Double Quantization (enrich)
│   ├── low_rank_adapters/     # Low-Rank Adapters (score)
│   ├── paged_optimizers/     # Paged Optimizers (enrich)
│   ├── activation_checkpointing/     # Activation Checkpointing (enrich)
├── application/     # orchestrator, handlers, bus, unit of work
├── resilience/      # breaker, retry, deadline, bulkhead, rate limiter
├── governance/      # policy engine, RBAC, redaction
├── observability/   # logging, tracing, metrics, audit, health
├── workflows/       # run state machine and checkpoints
├── plugins/         # stage registry and lifecycle hooks
├── adapters/        # HTTP, CLI, and outbound adapters
├── container.py     # composition root
└── stage_catalog.py # default topology for qlora-memory-lab
tests/               # unit, integration, contract, property, e2e
docs/                # architecture, ADRs, components, runbooks, API
deploy/              # Kubernetes manifests and Helm chart
examples/            # sample requests and corpus for QLoRA Memory Lab
benchmarks/          # throughput and latency harness
```

## Testing strategy

| Layer | Location | What it proves for **QLoRA Memory Lab** |
|---|---|---|
| Unit | `tests/unit/` | each module in isolation with fake clocks and in-memory adapters |
| Component | `tests/unit/components/` | `test_component_nf4_quantization.py`, `test_component_double_quantization.py`, `test_component_low_rank_adapters.py`, and `test_component_paged_optimizers.py` honour their contracts |
| Contract | `tests/contract/` | adapters satisfy ports; every registered stage honours the stage contract |
| Integration | `tests/integration/` | orchestrator, HTTP, CLI, degradation, and breaker behaviour |
| Property | `tests/property/` | seeded randomized requests never violate ordering or access invariants |
| Scenario | `tests/e2e/` | data-driven scenarios in `tests/fixtures/scenarios.json` |

```bash
make test
make test-fast
make bench
```

## Extending the pipeline

Register a new stage for **QLoRA Memory Lab** without touching the orchestrator:

```python
from qlora_memory_lab.plugins.registry import StageRegistry
from qlora_memory_lab.stage_catalog import register_all
from qlora_memory_lab.stages.base import Stage

class QloraSignal(Stage):
    role = 'score'
    def process(self, ctx):
        # project-specific enrichment for QLoRA Memory Lab
        for c in ctx.candidates:
            c.score += 0.01
        ctx.candidates.sort(key=lambda c: -c.score)

registry = StageRegistry()
register_all(registry)
registry.register('qlora_signal', 'score', lambda s: QloraSignal('qlora_signal', s), source="plugin")
```

Then add `'qlora_signal'` to `pipeline.stages`. See
[docs/guides/extending-stages.md](docs/guides/extending-stages.md) and
[examples/custom_stage_plugin.py](examples/custom_stage_plugin.py).

## Deployment

- Container image: [`Dockerfile`](Dockerfile) (non-root, health-checked) for `qlora_memory_lab`.
- Local stack: [`docker-compose.yml`](docker-compose.yml).
- Kubernetes: [`deploy/k8s/`](deploy/k8s/) (Deployment, Service, HPA, PDB, NetworkPolicy, ConfigMap).
- Helm: [`deploy/helm/qlora-memory-lab/`](deploy/helm/qlora-memory-lab/).

```mermaid
flowchart LR
    lb[Ingress / load balancer] --> svc[Service]
    svc --> p1[qlora-memory-lab pod 1]
    svc --> p2[qlora-memory-lab pod 2]
    svc --> p3[qlora-memory-lab pod N]
    hpa[HorizontalPodAutoscaler] -. scales .-> p1
    cm[(ConfigMap: TOML profile)] -.-> p1
    prom[(Prometheus)] -. scrapes /metrics .-> svc
    pvc[(Volume: jsonl runs + audit)] -.-> p1
```

## Design integrity

Design decisions for **QLoRA Memory Lab** are recorded as ADRs under [docs/adr/](docs/adr/). The executable test suite in this repository is the authoritative check of runtime behaviour.

## Limitations

- The reference scorer is lexical (BM25-style). Production deployments should register a learned relevance model behind the same `RelevanceScorer` port.
- Persistence is in-memory or JSON Lines. Use a transactional store behind `RunRepository` for multi-replica deployments of **QLoRA Memory Lab**.
- The event bus and tracer are in-process. Bridge them to your platform's messaging and tracing systems via the provided ports.

## License

MIT. See [LICENSE](LICENSE).
