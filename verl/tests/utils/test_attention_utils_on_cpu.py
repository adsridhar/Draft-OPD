"""Padding must remain usable with SDPA and no FlashAttention installation."""

import builtins

import pytest
import torch

from verl.utils import attention_utils


def test_padding_without_flash_attention(monkeypatch):
    original_import = builtins.__import__

    def without_flash_attention(name, *args, **kwargs):
        if name.startswith("flash_attn"):
            raise ModuleNotFoundError("No module named 'flash_attn'", name="flash_attn")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", without_flash_attention)
    values = torch.randn(2, 5, 3, requires_grad=True)
    mask = torch.tensor([[0, 0, 1, 1, 1], [1, 1, 1, 1, 0]])
    packed, indices, offsets, max_length, *_ = attention_utils.unpad_input(values, mask)
    torch.testing.assert_close(packed, values[mask.bool()])
    assert offsets.tolist() == [0, 3, 7]
    assert max_length == 4
    restored = attention_utils.pad_input(packed, indices, 2, 5)
    torch.testing.assert_close(restored, values * mask.unsqueeze(-1))
    restored.sum().backward()
    torch.testing.assert_close(values.grad, mask.unsqueeze(-1).expand_as(values).float())


def test_flash_attention_dependency_errors_are_not_hidden(monkeypatch):
    original_import = builtins.__import__

    def broken_flash_attention(name, *args, **kwargs):
        if name.startswith("flash_attn"):
            raise ModuleNotFoundError("Missing transitive dependency", name="flash_attn_2_cuda")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", broken_flash_attention)
    with pytest.raises(ModuleNotFoundError, match="Missing transitive dependency"):
        attention_utils._get_attention_functions()
