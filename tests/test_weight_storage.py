import pytest

from qlora_memory_lab.weight_storage import compare_storage, packed_bytes


def test_packed_storage():
    assert packed_bytes(3, 4) == 2
    assert compare_storage(4096, 4096, 8) == {
        "adapter_bytes": 131072, "lora_bytes": 33685504, "qlora_bytes": 8519680,
    }


def test_double_rank_changes_both_totals_equally():
    small = compare_storage(4096, 4096, 8)
    large = compare_storage(4096, 4096, 16)
    for key in ("lora_bytes", "qlora_bytes"):
        assert large[key] - small[key] == 131072


def test_invalid_rank():
    with pytest.raises(ValueError):
        compare_storage(8, 4, 5)
