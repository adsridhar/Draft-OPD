"""Independent value/gradient checks for the B/C loss experiments."""

import pytest
import torch
import torch.nn.functional as F
from d3d_opd.loss import KLSettings, exact_kl_sums, normalized_kl, stream_weights


@pytest.mark.parametrize("tail", [1.0, 0.1])
def test_hard_ce_clipped_reverse_kl_matches_reference_and_accumulation(tail):
    torch.manual_seed(381)
    settings = KLSettings(1, 1, 0.9, mode="hard_ce_rkl", post_rejection_weight=tail)
    logits = (torch.randn(3, 15, 7) * 3).requires_grad_()
    teacher = (torch.randn_like(logits) * 4).requires_grad_()
    counts = torch.tensor([0, 4, 15])
    weights, reverse_weights = stream_weights(counts, settings=settings)
    expected_weights = torch.tensor([[1.0 if i <= r else tail for i in range(15)] for r in counts.tolist()])
    torch.testing.assert_close(weights, expected_weights)
    sums, denominators = exact_kl_sums(logits, teacher, weights, reverse_weights, settings=settings)
    actual = normalized_kl(sums, denominators, settings=settings, world_size=1)
    ce = F.cross_entropy(logits.reshape(-1, 7), teacher.detach().argmax(-1).flatten(), reduction="none").reshape(3, 15)
    log_q = logits.log_softmax(-1)
    log_p = teacher.detach().log_softmax(-1)
    entries = log_q.exp() * (log_q - log_p)
    assert (entries > 0.01).any() and (entries < 0).any()
    reverse = torch.minimum(entries, torch.full_like(entries, 0.01)).sum(-1)
    expected = ((0.8 * ce + 0.2 * reverse) * expected_weights).sum() / expected_weights.sum()
    torch.testing.assert_close(actual, expected)
    (expected_grad,) = torch.autograd.grad(expected, logits, retain_graph=True)
    (actual_grad,) = torch.autograd.grad(actual, logits, retain_graph=True)
    torch.testing.assert_close(actual_grad, expected_grad)
    # Uneven microbatches plus an empty rank must preserve the whole-update gradient.
    pieces = []
    for i in range(3):
        local, _ = exact_kl_sums(
            logits[i : i + 1], teacher[i : i + 1], weights[i : i + 1], weights[i : i + 1], settings=settings
        )
        pieces.append(normalized_kl(local, denominators, settings=settings, world_size=4))
    zero = torch.zeros_like(weights[:1])
    empty, empty_counts = exact_kl_sums(logits[:1], teacher[:1], zero, zero, settings=settings)
    pieces.append(normalized_kl(empty, denominators, settings=settings, world_size=4))
    torch.testing.assert_close(empty_counts, torch.zeros(2))
    (accum_grad,) = torch.autograd.grad(sum(pieces) / 4, logits)
    torch.testing.assert_close(accum_grad, expected_grad)
    assert teacher.grad is None


@pytest.mark.parametrize(
    "kwargs", [dict(mode="bad"), dict(hard_ce_weight=1.1), dict(reverse_clip=0), dict(post_rejection_weight=-0.1)]
)
def test_invalid_experiment_settings(kwargs):
    with pytest.raises(ValueError):
        KLSettings(1, 1, 0.9, **kwargs)
