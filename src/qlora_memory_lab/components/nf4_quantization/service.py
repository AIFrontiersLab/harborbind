"""NF4 Quantization service.

Role: ``score``. Blends upstream prior scores with query-aware relevance and reorders candidates.

Responsibility (from the architecture specification):
    Base model weights are quantized to 4-bit NormalFloat (NF4) format to reduce memory footprint by ~50% compared to 16-bit, while preserving model fidelity better than standard INT4.

The service specialises :class:`ScoreStage` and wraps it with this
component's contract checks, metrics, and per-run report.
"""

from __future__ import annotations

from qlora_memory_lab.components.nf4_quantization.config import CONFIG, Nf4QuantizationConfig
from qlora_memory_lab.components.nf4_quantization.models import Nf4QuantizationInput, Nf4QuantizationReport
from qlora_memory_lab.components.nf4_quantization.validators import validate_input, validate_output
from qlora_memory_lab.stages.score import ScoreStage

METRIC_PREFIX = "component_nf4_quantization"
RUNS = f"{METRIC_PREFIX}_runs_total"
CANDIDATES_OUT = f"{METRIC_PREFIX}_candidates_out"
REMOVED = f"{METRIC_PREFIX}_removed_total"


def record_metrics(metrics, report: Nf4QuantizationReport) -> None:
    if metrics is None:
        return
    metrics.inc(RUNS)
    metrics.observe(CANDIDATES_OUT, report.candidates_out)
    if report.removed:
        metrics.inc(REMOVED, len(report.removed))


class Nf4QuantizationService(ScoreStage):
    def __init__(self, services, config: Nf4QuantizationConfig = CONFIG) -> None:
        super().__init__(config.name, services, description=config.responsibility)
        self.config = config

    def process(self, ctx) -> None:
        validate_input(ctx, self.config)
        before = Nf4QuantizationInput.from_context(ctx)
        super().process(ctx)
        if ctx.halted and not ctx.candidates:
            report = Nf4QuantizationReport.diff(self.name, before, [], halted=True)
        else:
            validate_output(ctx, before, self.config)
            report = Nf4QuantizationReport.diff(self.name, before, [c.doc_id for c in ctx.candidates])
        ctx.metadata.setdefault("reports", {})[self.name] = report.to_dict()
        record_metrics(self.services.metrics, report)

    def describe(self) -> dict:
        info = super().describe()
        info.update({"display_name": self.config.display_name, "interface": self.config.interface})
        return info
