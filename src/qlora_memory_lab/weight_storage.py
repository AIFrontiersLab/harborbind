"""Ideal packed weight bytes for one frozen linear layer and its LoRA adapter.

Excludes quantization metadata, padding, activations, gradients and optimizer state.
This is arithmetic, not a measurement of training memory or model quality.
"""


def packed_bytes(elements: int, bits: int) -> int:
    return (elements * bits + 7) // 8


def compare_storage(inputs: int, outputs: int, rank: int) -> dict[str, int]:
    if min(inputs, outputs, rank) <= 0 or rank > min(inputs, outputs):
        raise ValueError("Use positive dimensions and a rank no larger than either dimension")
    base = inputs * outputs
    adapter = rank * (inputs + outputs)
    adapter_bytes = packed_bytes(adapter, 16)
    return {
        "adapter_bytes": adapter_bytes,
        "lora_bytes": packed_bytes(base, 16) + adapter_bytes,
        "qlora_bytes": packed_bytes(base, 4) + adapter_bytes,
    }


if __name__ == "__main__":
    for rank in (8, 16):
        print(rank, compare_storage(4096, 4096, rank))
