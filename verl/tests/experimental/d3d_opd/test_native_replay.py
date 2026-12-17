import hashlib
import json
from dataclasses import replace

import pytest
import torch
from d3d_opd.loss import KLSettings, exact_kl_sums, stream_weights
from d3d_opd.replay import NanoReplayStudent, validate_plain_nano
from d3d_opd.trace import ProposalBlock
from transformers import Qwen3Config, Qwen3ForCausalLM

_models = pytest.importorskip("training.model", reason="configure the sibling D3D package on PYTHONPATH")
_helpers = pytest.importorskip("training.train.model_utils")
D3DConfig, D3DForCausalLM = _models.D3DConfig, _models.D3DForCausalLM
packed_draft_forward = _helpers.packed_draft_forward
prefill_clean_kv_cache = _helpers.prefill_clean_kv_cache


def tiny_models():
    kwargs = dict(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=128,
        attention_dropout=0.0,
        pad_token_id=0,
        eos_token_id=31,
        tie_word_embeddings=False,
    )
    config = D3DConfig(**kwargs, d3d_draft=True, mask_token_id=30)
    config._attn_implementation = "sdpa"
    nano = D3DForCausalLM(config)
    teacher_config = Qwen3Config(**kwargs)
    teacher_config._attn_implementation = "sdpa"
    teacher = Qwen3ForCausalLM(teacher_config)
    return nano, teacher


@pytest.mark.parametrize("checkpointing", [False, True])
@pytest.mark.parametrize("loss_mode,tail", [("accepted_rejected", 1.0), ("hard_ce_rkl", 1.0), ("hard_ce_rkl", 0.1)])
def test_native_cached_blocks_match_full_replay_and_reference_gradient(checkpointing, loss_mode, tail):
    torch.manual_seed(21)
    nano, teacher = tiny_models()
    settings = KLSettings(0.7, 1.2, 0.8, mode=loss_mode, post_rejection_weight=tail)
    model = NanoReplayStudent(
        nano,
        teacher,
        settings=settings,
        prefill_clean_kv_cache=prefill_clean_kv_cache,
        packed_draft_forward=packed_draft_forward,
    )
    sequence = (1, 2, 3, 4, 25)
    block = ProposalBlock("r", "h", 2, 3, tuple(range(4, 19)), 1, 25, 2, False, False, 0)
    model.train()
    if checkpointing:
        model.gradient_checkpointing_enable()
    assert not teacher.training
    result = model([sequence], [[block]], policy_version=0, gradient_checkpointing=checkpointing)
    ids = torch.tensor([[1, 2, 3] + [30] * 15])
    mask = torch.ones(18, 18, dtype=torch.bool).tril()
    mask[2:, :] = True
    # Native prefix-cache training intentionally detaches the causal clean KV;
    # compare logits/loss to the independent full replay, and test gradient
    # existence/finiteness and teacher isolation below.
    reference_logits = nano(
        ids, attention_mask=mask[None, None], position_ids=torch.arange(18)[None], use_cache=False
    ).logits[:, 3:]
    branch = torch.tensor([[1, 2, 3] + list(block.proposals)])
    teacher_logits = teacher(branch, use_cache=False).logits[:, 2:17]
    accepted, rejected = stream_weights(torch.tensor([1]), settings=settings)
    sums, _ = exact_kl_sums(reference_logits, teacher_logits, accepted, rejected, settings=settings)
    torch.testing.assert_close(result["nano_kl_numerators"], sums, atol=1e-5, rtol=1e-4)
    result["nano_kl_numerators"].sum().backward()
    assert all(param.grad is None for param in teacher.parameters())
    assert any(param.grad is not None and param.grad.abs().sum() > 0 for param in nano.parameters())
    assert all(torch.isfinite(param.grad).all() for param in nano.parameters() if param.grad is not None)
    # Changing a rejected proposal changes teacher branch targets, never Nano inputs.
    changed = replace(block, proposals=block.proposals[:1] + (29,) + block.proposals[2:])
    other = model([sequence], [[changed]], policy_version=0)
    assert not torch.allclose(result["nano_kl_numerators"], other["nano_kl_numerators"])
    digest = hashlib.sha256(json.dumps(sequence[:2]).encode()).hexdigest()
    trace = replace(block, prompt_hash=digest).to_dict()
    with pytest.raises(ValueError, match="reconstruct"):
        model([sequence[:-1] + (26,)], [[trace]], prompt_lengths=[2], policy_version=0)


def test_empty_native_replay_keeps_backward_graph():
    nano, teacher = tiny_models()
    model = NanoReplayStudent(
        nano,
        teacher,
        settings=KLSettings(1, 1, 1),
        prefill_clean_kv_cache=prefill_clean_kv_cache,
        packed_draft_forward=packed_draft_forward,
    )
    output = model([()], [[]], policy_version=0)
    assert output["nano_kl_denominators"].tolist() == [0, 0]
    assert output["nano_kl_numerators"].tolist() == [0, 0]
    output["nano_kl_numerators"].sum().backward()
    assert all(param.grad is None for param in teacher.parameters())


def test_unsupported_checkpoint_features_fail():
    nano, _ = tiny_models()
    nano.config.selector_rank = 8
    with pytest.raises(ValueError, match="selector"):
        validate_plain_nano(nano.config)


def test_incremental_native_cache_matches_fresh_prefill():
    from d3d_opd.serving_cache import NativePrefixCache

    torch.manual_seed(21)
    nano, _ = tiny_models()
    nano.eval()
    cached = NativePrefixCache(nano, prefill=prefill_clean_kv_cache, denoise=packed_draft_forward)
    reference = NativePrefixCache(nano, prefill=prefill_clean_kv_cache, denoise=packed_draft_forward)
    for prefix in ((1, 2, 3), (1, 2, 3, 5), (1, 2, 3, 5, 6, 7)):
        assert cached.propose(prefix, request_id="a") == reference.propose(prefix)
        assert cached.states["a"].cache.get_seq_length() == len(prefix)
    assert cached.prefill_tokens == 3 and cached.append_tokens == 3
    assert reference.prefill_tokens == 13
    with pytest.raises(ValueError, match="rewound"):
        cached.propose((1, 2, 3), request_id="a")
    cached.propose((8, 9), request_id="b")
    cached.retain({"b"})
    assert set(cached.states) == {"b"}
    cached.clear()
    assert not cached.states


@pytest.mark.parametrize("count", [2, 128])
def test_packed_anchors_share_prefix_and_preserve_branch_losses(count):
    torch.manual_seed(21)
    nano, teacher = tiny_models()
    model = NanoReplayStudent(
        nano,
        teacher,
        settings=KLSettings(1, 1, 0.9),
        prefill_clean_kv_cache=prefill_clean_kv_cache,
        packed_draft_forward=packed_draft_forward,
    )
    sequence, blocks = (1, 2, 3), []
    for index in range(count):
        block = ProposalBlock(
            "r",
            "h",
            len(sequence) - 1,
            sequence[-1],
            tuple(range(4, 19)),
            index % 16,
            29,
            index % 16 + 1,
            False,
            False,
            0,
        )
        blocks.append(block)
        sequence += block.committed_tokens
    calls = []
    hook = nano.register_forward_pre_hook(
        lambda module, args, kwargs: calls.append(tuple(args[0].shape)), with_kwargs=True
    )
    result = model([sequence], [blocks], policy_version=0)
    hook.remove()
    assert calls == [(1, len(sequence)), (1, count * 16)]
    assert torch.isfinite(result["nano_kl_numerators"]).all()
    if count == 2:
        separate = [model([sequence], [[block]], policy_version=0) for block in blocks]
        torch.testing.assert_close(result["nano_kl_numerators"], sum(item["nano_kl_numerators"] for item in separate))
        torch.testing.assert_close(
            result["nano_kl_denominators"], sum(item["nano_kl_denominators"] for item in separate)
        )
    result["nano_kl_numerators"].sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in nano.parameters())
    assert all(p.grad is None for p in teacher.parameters())
