import pytest
import torch
from d3d_opd.export_nano import merge_parameter


def test_merge_uneven_shards_preserves_dtype_values_and_shape():
    expected = torch.arange(35, dtype=torch.float32).reshape(7, 5)
    actual = merge_parameter(list(expected.tensor_split(3, dim=0)), expected.shape, 0)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    assert actual.dtype == expected.dtype


def test_merge_replicated_tensor_checks_rank_agreement():
    value = torch.arange(5)
    torch.testing.assert_close(merge_parameter([value, value.clone()], value.shape, None), value)
    with pytest.raises(ValueError, match="differ"):
        merge_parameter([value, value + 1], value.shape, None)


def test_merge_rejects_missing_or_incorrect_shards():
    with pytest.raises(ValueError, match="shape"):
        merge_parameter([torch.zeros(2, 3)], (4, 3), 0)
