import importlib.util
from pathlib import Path

import pytest
import torch

_path = Path(__file__).resolve().parents[4] / "sglang-dflash/python/sglang/srt/speculative/nano_weights.py"
_spec = importlib.util.spec_from_file_location("nano_weights", _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
NanoWeightUpdate = _module.NanoWeightUpdate


def test_bucket_commit_updates_full_nano_and_leaves_super_unchanged():
    nano = torch.nn.Linear(3, 5)
    teacher = torch.nn.Linear(3, 5)
    before = {name: value.detach().clone() for name, value in teacher.named_parameters()}
    update = NanoWeightUpdate(nano)
    update.apply([("weight", torch.ones_like(nano.weight))])
    assert update.pending_names == {"weight"}
    assert update.version == 0
    with pytest.raises(ValueError, match="incomplete"):
        update.apply([], version=1)
    update.apply([("bias", torch.zeros_like(nano.bias))])
    update.apply([], version=1)
    assert update.version == 1 and not update.pending_names
    torch.testing.assert_close(nano.weight, torch.ones_like(nano.weight))
    for name, value in teacher.named_parameters():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    update.apply([("weight", torch.ones_like(nano.weight)), ("bias", torch.ones_like(nano.bias))])
    with pytest.raises(ValueError, match="stale"):
        update.apply([], version=1)
    assert update.pending_names  # remain unavailable to serving after a failed commit


def test_partial_or_reshaped_weights_fail():
    nano = torch.nn.Linear(3, 5)
    update = NanoWeightUpdate(nano)
    with pytest.raises(ValueError, match="invalid"):
        update.apply([("main_model.weight", torch.ones_like(nano.weight))])
    with pytest.raises(ValueError, match="invalid"):
        update.apply([("weight", nano.weight[:, :1])])
    update.apply([("weight", torch.ones_like(nano.weight))])
    with pytest.raises(ValueError, match="duplicate"):
        update.apply([("weight", torch.ones_like(nano.weight))])
