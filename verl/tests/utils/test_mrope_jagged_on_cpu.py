"""Preserve mRoPE's sequence axis through distributed minibatch preparation."""

import pickle

import pytest
import torch
from tensordict import TensorDict

from verl.utils import tensordict_utils as tu
from verl.workers.utils.padding import left_right_2_no_padding


@pytest.mark.parametrize("lengths", [[754, 754, 711, 711], [754] * 4, [754, 700, 600, 511]])
@pytest.mark.parametrize("channels", [3, 4])
@pytest.mark.parametrize("transport", [False, True])
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_mrope_axis_survives_chunk_transport_and_minibatch_selection(lengths, channels, transport, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    width = max(lengths)
    ids = torch.arange(4 * width, device=device).reshape(4, width)
    positions = torch.arange(4 * channels * width, device=device).reshape(4, channels, width)
    mask = torch.arange(width, device=device)[None, :] >= width - torch.tensor(lengths, device=device)[:, None]
    expected = [positions[i, :, mask[i]].clone() for i in range(4)]
    batch = left_right_2_no_padding(TensorDict(dict(
        input_ids=ids, attention_mask=mask, position_ids=positions, response_mask=torch.ones(4, 1, device=device),
    ), batch_size=[4]))
    chunks = tu.chunk_tensordict(batch, 2)
    joined = tu.concat_nested_tensors([chunk["position_ids"] for chunk in chunks])
    for actual, reference in zip(joined.unbind(), expected, strict=True):
        torch.testing.assert_close(actual, reference)
    for rank, chunk in enumerate(chunks):
        if transport:
            chunk = pickle.loads(pickle.dumps(chunk.consolidate()))
            tu.maybe_fix_3d_position_ids(chunk)
            chunk = chunk.to(device)
        selected = tu.index_select_tensor_dict(chunk, [1, 0])
        for index, row in enumerate(selected["position_ids"].unbind()):
            torch.testing.assert_close(row, expected[rank * 2 + 1 - index])
        microbatch = tu.index_select_tensor_dict(selected, [0])
        torch.testing.assert_close(microbatch["position_ids"].unbind()[0], expected[rank * 2 + 1])
        assert microbatch["position_ids"]._ragged_idx == 2


def test_nested_reconstruction_preserves_gradients():
    rows = [torch.randn(3, requires_grad=True), torch.randn(5, requires_grad=True)]
    data = TensorDict(dict(value=torch.nested.as_nested_tensor(rows, layout=torch.jagged)), batch_size=[2])
    selected = tu.index_select_tensor_dict(data, [1, 0, 1])
    selected["value"].values().sum().backward()
    torch.testing.assert_close(rows[0].grad, torch.ones_like(rows[0]))
    torch.testing.assert_close(rows[1].grad, torch.full_like(rows[1], 2))
