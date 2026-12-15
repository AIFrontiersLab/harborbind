"""Double Quantization.

Quantization constants themselves are quantized to 8-bit to further reduce memory overhead associated with storing quantization parameters.
"""

from qlora_memory_lab.components.double_quantization.adapter import ROLE, build
from qlora_memory_lab.components.double_quantization.config import CONFIG, DoubleQuantizationConfig
from qlora_memory_lab.components.double_quantization.errors import DoubleQuantizationError
from qlora_memory_lab.components.double_quantization.service import DoubleQuantizationService

__all__ = ["CONFIG", "ROLE", "build", "DoubleQuantizationConfig", "DoubleQuantizationError", "DoubleQuantizationService"]
