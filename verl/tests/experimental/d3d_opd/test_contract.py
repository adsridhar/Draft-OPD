import json
from dataclasses import replace

import pytest
import torch
from d3d_opd.data import canonical_prompt, prepare_manifests
from d3d_opd.loss import KLSettings, exact_kl_sums, normalized_kl, stream_weights
from d3d_opd.trace import (
    ProposalBlock,
    RolloutTotals,
    generation_budget,
    rollout_metrics,
    select_blocks,
    validate_trace,
)


def block(**overrides):
    values = dict(
        request_id="r",
        prompt_hash="h",
        anchor_offset=1,
        anchor=2,
        proposals=tuple(range(3, 18)),
        accepted_count=1,
        correction=20,
        committed_count=2,
        eos=False,
        capped=False,
        policy_version=7,
    )
    return ProposalBlock(**(values | overrides))


def test_rejected_branch_and_roundtrip():
    trace = ProposalBlock.from_dict(json.loads(json.dumps(block().to_dict())))
    prefix, teacher = trace.replay((1, 2, 3, 20), policy_version=7)
    assert prefix == (1, 2)
    assert teacher[2] == (1, 2, 3, 4)  # rejected u=4, never correction=20
    assert trace.committed_tokens == (3, 20)
    assert validate_trace([trace], (1, 2), request_id="r", prompt_hash="h", policy_version=7) == (3, 20)


@pytest.mark.parametrize("accepted", [0, 15])
def test_first_rejection_and_full_acceptance(accepted):
    trace = block(accepted_count=accepted, committed_count=accepted + 1)
    assert len(trace.committed_tokens) == accepted + 1
    assert trace.committed_tokens[-1] == 20


@pytest.mark.parametrize("reason", ["eos", "capped"])
def test_trim_preserves_full_proposals(reason):
    trace = block(accepted_count=15, committed_count=1, **{reason: True})
    assert len(trace.proposals) == 15
    assert trace.accepted_count == 15
    assert trace.committed_tokens == (3,)
    with pytest.raises(ValueError, match="after EOS/cap"):
        validate_trace([trace, trace], (1, 2), request_id="r", prompt_hash="h", policy_version=7)


def test_trace_fails_on_stale_or_incomplete_blocks():
    with pytest.raises(ValueError, match="stale"):
        block().replay((1, 2), policy_version=8)
    with pytest.raises(ValueError, match="all 15"):
        block(proposals=(3,))
    with pytest.raises(ValueError, match="gap"):
        validate_trace(
            [replace(block(), anchor_offset=0, anchor=1)], (1, 2), request_id="r", prompt_hash="h", policy_version=7
        )


def test_context_budget():
    assert generation_budget(9216, 8192) == 7168
    with pytest.raises(ValueError):
        generation_budget(9217, 8192)


def test_actual_acceptance_counts_trimmed_drafts_and_bonus_separately():
    values = rollout_metrics([block(accepted_count=15, committed_count=1, eos=True), block()])
    assert values["nano/actual_rollout_al"] == 1
    assert values["nano/committed_tokens_per_verification"] == 1.5


def test_evaluation_totals_weight_blocks_and_elapsed_time_across_waves():
    totals = RolloutTotals()
    totals.add_wave([block(accepted_count=15, committed_count=1, eos=True)], completion_tokens=2, elapsed_seconds=2)
    totals.add_wave(
        [block(accepted_count=i, committed_count=i + 1) for i in (0, 1, 3)], completion_tokens=10, elapsed_seconds=4
    )
    values = totals.metrics()
    assert values["nano/verification_count"] == 4
    assert values["nano/actual_rollout_al"] == 1.25
    assert values["nano/committed_tokens_per_verification"] == 2
    assert values["nano/rollout_tokens_per_second"] == 2


def test_bootstrap_only_evaluation_has_throughput_without_fake_verifications():
    totals = RolloutTotals()
    totals.add_wave([], completion_tokens=1, elapsed_seconds=0.5)
    assert totals.metrics()["nano/actual_rollout_al"] == 0
    assert totals.metrics()["nano/rollout_tokens_per_second"] == 2


def test_block_selection_is_shared_and_reproducible():
    blocks = [replace(block(), anchor_offset=i) for i in range(10)]
    selected = select_blocks(blocks, limit=3, seed=18)
    assert selected == select_blocks(blocks, limit=3, seed=18)
    assert [value.to_dict() for value in selected] == select_blocks(
        [value.to_dict() for value in blocks], limit=3, seed=18
    )


def test_kl_matches_reference_values_and_gradients():
    torch.manual_seed(42)
    settings = KLSettings(0.7, 1.3, 0.9)
    logits = torch.randn(2, 15, 11, requires_grad=True)
    teacher = torch.randn_like(logits, requires_grad=True)
    accepted, rejected = stream_weights(torch.tensor([0, 4]), settings=settings)
    sums, counts = exact_kl_sums(logits, teacher, accepted, rejected)
    loss = normalized_kl(sums, counts, settings=settings, world_size=1)
    q, p = logits.softmax(-1), teacher.detach().softmax(-1)
    reference = (
        0.7 * ((p * (p.log() - q.log())).sum(-1) * accepted).sum() / accepted.sum()
        + 1.3 * ((q * (q.log() - p.log())).sum(-1) * rejected).sum() / rejected.sum()
    )
    torch.testing.assert_close(loss, reference)
    (actual_gradient,) = torch.autograd.grad(loss, logits, retain_graph=True)
    (expected_gradient,) = torch.autograd.grad(reference, logits)
    torch.testing.assert_close(actual_gradient, expected_gradient)
    loss.backward()
    assert teacher.grad is None


def test_global_normalization_with_empty_rank_and_accumulation():
    torch.manual_seed(6)
    settings = KLSettings(1.0, 2.0, 0.7)
    full = torch.randn(3, 15, 9, requires_grad=True)
    teacher = torch.randn_like(full)
    accepted, rejected = stream_weights(torch.tensor([15, 0, 2]), settings=settings)
    sums, counts = exact_kl_sums(full, teacher, accepted, rejected)
    reference = normalized_kl(sums, counts, settings=settings, world_size=1)
    (expected,) = torch.autograd.grad(reference, full, retain_graph=True)
    # Rank 0 has one accepted-only microbatch; rank 1 has two microbatches.
    # A third empty rank still participates, with a differentiable zero graph.
    local_losses = []
    for i in range(3):
        local, _ = exact_kl_sums(full[i : i + 1], teacher[i : i + 1], accepted[i : i + 1], rejected[i : i + 1])
        local_losses.append(normalized_kl(local, counts, settings=settings, world_size=3))
    dummy = full[:1] * 1.0
    zero = torch.zeros_like(accepted[:1])
    empty, _ = exact_kl_sums(dummy, teacher[:1], zero, zero)
    local_losses.append(normalized_kl(empty, counts, settings=settings, world_size=3))
    (actual,) = torch.autograd.grad(sum(local_losses) / 3, full)
    torch.testing.assert_close(actual, expected)


def test_fractional_rejected_denominator_and_both_empty():
    settings = KLSettings(1.0, 1.0, 0.1)
    numerator = torch.tensor([0.0, 0.02], requires_grad=True)
    loss = normalized_kl(numerator, torch.tensor([0.0, 0.1]), settings=settings, world_size=1)
    torch.testing.assert_close(loss, torch.tensor(0.2))
    empty = normalized_kl(numerator * 0, torch.zeros(2), settings=settings, world_size=1)
    empty.backward()
    assert torch.isfinite(numerator.grad).all()


def row(text, **extra):
    return {"messages": [{"role": "user", "content": text}, {"role": "assistant", "content": "original"}], **extra}


def test_data_audit_and_disjoint_deterministic_splits(tmp_path):
    source = tmp_path / "base.jsonl"
    stage = tmp_path / "initialization.jsonl"
    stage.write_text(json.dumps(row("used in LLaVA")) + "\n")
    records = [
        row("used in LLaVA"),
        row("a"),
        row("a"),
        row("b"),
        row("c"),
        row("d"),
        row("media", images=["image.png"]),
    ]
    source.write_text("".join(json.dumps(record) + "\n" for record in records))
    reports = []
    for name in ("one", "two"):
        output = tmp_path / name
        reports.append(prepare_manifests(source, [stage], output, evaluation_size=1, train_size=2, seed=12))
        train = [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()]
        evaluation = [json.loads(line) for line in (output / "evaluation.jsonl").read_text().splitlines()]
        assert not {x["prompt_hash"] for x in train} & {x["prompt_hash"] for x in evaluation}
        assert all(x["messages"][-1]["role"] == "user" for x in train + evaluation)
    assert reports[0] == reports[1]
    assert reports[0]["counts"] == dict(
        source_rows=7,
        initialization_overlap=1,
        duplicate_prompt=1,
        media=1,
        eligible_unique=4,
        train=2,
        evaluation=1,
        eligible_unselected=1,
    )
    assert len(source.read_text().splitlines()) == 7


def test_text_parts_deduplicate_and_media_is_explicit():
    plain, _ = canonical_prompt(row("hello"))
    parts, _ = canonical_prompt(row([{"type": "text", "text": "hello"}]))
    assert plain == parts
    assert canonical_prompt(row([{"type": "image", "url": "x"}]))[1] == "media"


def test_multiturn_manifest_does_not_remove_previous_assistant_turn():
    messages = [
        {"role": "user", "content": "one"},
        {"role": "assistant", "content": "answer"},
        {"role": "user", "content": "two"},
    ]
    prompt, reason = canonical_prompt({"messages": messages + [{"role": "assistant", "content": "target"}]})
    assert reason is None and prompt == messages
    assert canonical_prompt({"messages": prompt}) == (prompt, None)


def test_complement_mapping_preserves_base_corpus_row_ids(tmp_path):
    source, stage = tmp_path / "source.jsonl", tmp_path / "stage.jsonl"
    source.write_text(json.dumps(row("a")) + "\n" + json.dumps(row("b")) + "\n")
    stage.write_text(json.dumps(row("used")) + "\n")
    mapping = tmp_path / "rows.json"
    mapping.write_text("[101, 203]")
    output = tmp_path / "split"
    prepare_manifests(source, [stage], output, train_size=1, evaluation_size=1, seed=42, source_row_ids=mapping)
    records = [json.loads((output / f"{name}.jsonl").read_text()) for name in ("train", "evaluation")]
    assert {record["source_row_id"] for record in records} == {101, 203}
    assert {record["source_line"] for record in records} == {0, 1}
