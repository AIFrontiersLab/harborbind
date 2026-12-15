"""NF4 Quantization.

Base model weights are quantized to 4-bit NormalFloat (NF4) format to reduce memory footprint by ~50% compared to 16-bit, while preserving model fidelity better than standard INT4.
"""

from qlora_memory_lab.components.nf4_quantization.adapter import ROLE, build
from qlora_memory_lab.components.nf4_quantization.config import CONFIG, Nf4QuantizationConfig
from qlora_memory_lab.components.nf4_quantization.errors import Nf4QuantizationError
from qlora_memory_lab.components.nf4_quantization.service import Nf4QuantizationService

__all__ = ["CONFIG", "ROLE", "build", "Nf4QuantizationConfig", "Nf4QuantizationError", "Nf4QuantizationService"]
