"""Check real Nano/Super checkpoint loading and native B16 replay on one GPU.

This is a functional validation: no optimizer, dataset split or training loop.
Only compact token traces, parity diagnostics and memory counts are persisted.
"""

import argparse
import json
import platform
import traceback
from pathlib import Path
from types import SimpleNamespace

import torch
from training.train.model_utils import (
    load_draft_checkpoint,
    packed_draft_forward,
    prefill_clean_kv_cache,
    teacher_logits_at_positions,
)
from training.train.teacher import load_cosmos_teacher

from verl.experimental.d3d_opd.loss import KLSettings
from verl.experimental.d3d_opd.replay import NanoReplayStudent, validate_plain_nano
from verl.experimental.d3d_opd.tokenizer import load_nano_tokenizer
from verl.experimental.d3d_opd.trace import ProposalBlock


@torch.no_grad()
def check(nano, teacher, tokenizer, text, device, allow_numerical_diff=False):
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": text}],
        tokenize=True,
        add_generation_prompt=True,
        enable_thinking=True,
    )
    prompt_ids = torch.tensor([prompt], device=device)
    bootstrap = (
        teacher_logits_at_positions(
            teacher,
            prompt_ids,
            torch.tensor([len(prompt)], device=device),
            torch.tensor([[len(prompt) - 1]], device=device),
            torch.ones((1, 1), dtype=torch.bool, device=device),
        )
        .argmax(-1)
        .item()
    )
    prefix = prompt + [bootstrap]
    anchor = len(prefix) - 1
    clean = torch.tensor([prefix], device=device)
    cache = prefill_clean_kv_cache(nano, clean, torch.tensor([len(prefix)], device=device))
    block_ids = torch.full((1, 16), nano.config.mask_token_id, device=device, dtype=torch.long)
    block_ids[0, 0] = bootstrap
    keys = torch.arange(len(prefix) + 16, device=device)
    mask = ((keys < anchor) | (keys >= len(prefix)))[None, None, None].expand(1, 1, 16, -1)
    batch = SimpleNamespace(
        draft_input_ids=block_ids,
        anchor_positions=torch.tensor([[anchor]], device=device),
        position_ids=torch.arange(anchor, anchor + 16, device=device)[None],
        attention_mask=mask,
        logit_keep_indices=torch.arange(1, 16, device=device),
    )
    cached = packed_draft_forward(nano, batch, clean_cache=cache, gradient_checkpointing=False).logits
    del cache
    full_ids = torch.tensor([prefix + [nano.config.mask_token_id] * 15], device=device)
    full_mask = torch.ones((len(prefix) + 15,) * 2, dtype=torch.bool, device=device).tril()
    full_mask[anchor:, :] = True
    reference = nano(
        full_ids,
        attention_mask=full_mask[None, None],
        position_ids=torch.arange(full_ids.shape[1], device=device)[None],
        logits_to_keep=torch.arange(anchor + 1, anchor + 16, device=device),
        use_cache=False,
    ).logits
    proposals = cached[0].argmax(-1).tolist()
    greedy_equal = proposals == reference[0].argmax(-1).tolist()
    max_error = (cached.float() - reference.float()).abs().max().item()
    if not greedy_equal and not allow_numerical_diff:
        raise AssertionError(f"cached/full Nano greedy proposal mismatch; max logit error={max_error}")
    branch = torch.tensor([prefix + proposals], device=device)
    target_logits = teacher_logits_at_positions(
        teacher,
        branch,
        torch.tensor([branch.shape[1]], device=device),
        torch.arange(anchor, anchor + 16, device=device)[None],
        torch.ones((1, 16), dtype=torch.bool, device=device),
    )
    target_tokens = target_logits.argmax(-1).tolist()
    accepted = 0
    while accepted < 15 and proposals[accepted] == target_tokens[accepted]:
        accepted += 1
    correction = target_tokens[accepted]
    committed = proposals[:accepted] + [correction]
    eos = tokenizer.eos_token_id in committed
    if eos:
        committed = committed[: committed.index(tokenizer.eos_token_id) + 1]
    trace = ProposalBlock(
        "native-gpu",
        "native-smoke",
        anchor,
        bootstrap,
        tuple(proposals),
        accepted,
        correction,
        len(committed),
        eos,
        False,
        0,
    )
    student = NanoReplayStudent(
        nano,
        teacher,
        settings=KLSettings(1, 1, 1),
        prefill_clean_kv_cache=prefill_clean_kv_cache,
        packed_draft_forward=packed_draft_forward,
    ).eval()
    output = student([prefix + committed], [[trace]], policy_version=0)
    sums = output["nano_kl_numerators"]
    assert torch.isfinite(sums).all(), "non-finite full-vocabulary KL"
    return {
        "prompt_tokens": len(prompt),
        "bootstrap": bootstrap,
        "trace": trace.to_dict(),
        "committed_text": tokenizer.decode([bootstrap] + committed),
        "greedy_parity": greedy_equal,
        "max_logit_error": max_error,
        "exact_kl_sums": sums.tolist(),
        "stream_counts": output["nano_kl_denominators"].tolist(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nano-checkpoint", required=True)
    parser.add_argument("--target-checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--nano-dtype", choices=["bfloat16", "float32"], default="bfloat16")
    parser.add_argument(
        "--allow-numerical-diff",
        action="store_true",
        help="Record cached/full greedy differences without failing; use after FP32 parity passes",
    )
    args = parser.parse_args()
    report = {
        "status": "running",
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "architecture": platform.machine(),
        "nano_checkpoint": args.nano_checkpoint,
        "target_checkpoint": args.target_checkpoint,
        "nano_dtype": args.nano_dtype,
    }
    try:
        assert torch.cuda.is_available(), "CUDA is required"
        device = torch.device(args.device)
        torch.cuda.set_device(device)
        torch.set_float32_matmul_precision("highest")
        report["gpu"] = torch.cuda.get_device_name(device)
        report["gpu_bytes"] = torch.cuda.get_device_properties(device).total_memory
        tokenizer = load_nano_tokenizer(args.nano_checkpoint)
        print("Loading plain Nano", flush=True)
        nano = load_draft_checkpoint(
            args.nano_checkpoint, dtype=getattr(torch, args.nano_dtype), attn_implementation="sdpa"
        )
        validate_plain_nano(nano.config)
        nano.to(device).eval()
        print("Loading frozen Super", flush=True)
        teacher = load_cosmos_teacher(
            args.target_checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", device=device
        )
        versions = [parameter._version for parameter in teacher.parameters()]
        report["nano_parameters"] = sum(parameter.numel() for parameter in nano.parameters())
        report["super_parameters"] = sum(parameter.numel() for parameter in teacher.parameters())
        report["checks"] = []
        for text in ("What is 2 + 2?", "Name one primary color.", "Write a short greeting."):
            print(f"Checking prompt: {text}", flush=True)
            report["checks"].append(check(nano, teacher, tokenizer, text, device, args.allow_numerical_diff))
        assert versions == [parameter._version for parameter in teacher.parameters()]
        assert not any(parameter.requires_grad or parameter.grad is not None for parameter in teacher.parameters())
        report.update(
            status="passed",
            super_frozen=True,
            super_parameter_versions_unchanged=True,
            peak_allocated_bytes=torch.cuda.max_memory_allocated(device),
            peak_reserved_bytes=torch.cuda.max_memory_reserved(device),
        )
    except Exception:
        report.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps({key: value for key, value in report.items() if key != "checks"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
