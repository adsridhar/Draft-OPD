"""Benchmark native cache reuse and backpropagate through real rollout anchors.

Run after validate_serving_multimodal.py; no optimizer or checkpoint writes.
"""

import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image
from training.train.model_utils import (
    load_draft_checkpoint,
    packed_draft_forward,
    prefill_clean_kv_cache,
)
from training.train.teacher import load_cosmos_teacher
from transformers import AutoProcessor

from verl.experimental.d3d_opd.loss import KLSettings, normalized_kl
from verl.experimental.d3d_opd.media import MEDIA_KEYS, NanoVision
from verl.experimental.d3d_opd.replay import NanoReplayStudent
from verl.experimental.d3d_opd.serving_cache import NativePrefixCache
from verl.experimental.d3d_opd.trace import validate_sequence_trace


def timestamp():
    torch.cuda.synchronize()
    return time.perf_counter()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nano-checkpoint", required=True)
    parser.add_argument("--target-checkpoint", required=True)
    parser.add_argument("--rollout-directory", type=Path, required=True)
    parser.add_argument("--prefix-length", type=int, default=2048)
    parser.add_argument("--benchmark-only", action="store_true")
    args = parser.parse_args()
    torch.cuda.set_device(0)
    nano = load_draft_checkpoint(args.nano_checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa")
    nano.to("cuda").eval()
    report = dict(status="running", checks=[])
    # Identical prescribed committed prefixes isolate cache speed from changes
    # in acceptance, output length, and BF16 near-tie argmax differences.
    NativePrefixCache(nano, prefill=prefill_clean_kv_cache, denoise=packed_draft_forward).propose(
        (42,) * args.prefix_length
    )
    proposals = []
    for cached in (False, True):
        cache = NativePrefixCache(nano, prefill=prefill_clean_kv_cache, denoise=packed_draft_forward)
        started = timestamp()
        results = [
            cache.propose((42,) * (args.prefix_length + 6 * i), request_id="bench" if cached else None)
            for i in range(32)
        ]
        seconds = timestamp() - started
        proposals.append(results)
        report["checks"].append(
            dict(
                cached=cached,
                rounds=32,
                seconds=seconds,
                prefill_tokens=cache.prefill_tokens,
                append_tokens=cache.append_tokens,
            )
        )
        if cached:
            assert cache.prefill_tokens == args.prefix_length and cache.append_tokens == 186
        cache.clear()
    report["cache_speedup"] = report["checks"][0]["seconds"] / report["checks"][1]["seconds"]
    report["bf16_proposal_agreement"] = sum(
        x == y for a, b in zip(*proposals, strict=True) for x, y in zip(a[1:], b[1:], strict=True)
    ) / (32 * 15)
    print(json.dumps(report), flush=True)
    if args.benchmark_only:
        report.update(status="passed", prefix_tokens=args.prefix_length)
        path = args.rollout_directory / f"cache-benchmark-{args.prefix_length}.json"
        path.write_text(json.dumps(report, indent=2) + "\n")
        return
    vision = NanoVision.load(nano.config.cosmos3_source, dtype=torch.bfloat16, device="cuda")
    teacher = load_cosmos_teacher(
        args.target_checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", device="cuda"
    )
    processor = AutoProcessor.from_pretrained(args.target_checkpoint)
    versions = [p._version for p in teacher.parameters()]
    model = NanoReplayStudent(
        nano,
        teacher,
        settings=KLSettings(1, 1, 0.9),
        prefill_clean_kv_cache=prefill_clean_kv_cache,
        packed_draft_forward=packed_draft_forward,
        blocks_per_prompt=128,
        vision=vision,
    )
    model.gradient_checkpointing_enable()
    for kind in ("text", "image", "video"):
        media = {}
        if kind == "text":
            prompt = json.loads((args.rollout_directory / "rounds128-prompt.json").read_text())
            filename = "rounds128-response.json"
        else:
            messages = [
                {"role": "user", "content": [{"type": kind}, {"type": "text", "text": "Describe what you see."}]}
            ]
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            video = torch.stack(
                [torch.zeros(3, 64, 64, dtype=torch.uint8), torch.full((3, 64, 64), 255, dtype=torch.uint8)]
            )
            kwargs = (
                dict(images=[Image.new("RGB", (64, 64), "red")])
                if kind == "image"
                else dict(
                    videos=[video],
                    video_metadata=[
                        dict(
                            fps=2.0,
                            frames_indices=[0, 1],
                            total_num_frames=2,
                            duration=1.0,
                            video_backend="torchvision",
                        )
                    ],
                    do_sample_frames=False,
                )
            )
            encoded = processor(text=[text], return_tensors="pt", **kwargs).to("cuda")
            prompt = encoded["input_ids"][0].tolist()
            media = {key: value for key, value in encoded.items() if key in MEDIA_KEYS}
            filename = f"serving-{kind}-response.json"
        rollout = json.loads((args.rollout_directory / filename).read_text())
        blocks = rollout["meta_info"]["nano_blocks"]
        sequence = prompt + rollout["output_ids"]
        validate_sequence_trace(sequence, blocks, prompt_length=len(prompt), policy_version=0)
        if kind == "text":
            assert len(blocks) == 128
        started = timestamp()
        model.train()
        result = model(
            [sequence],
            [blocks],
            policy_version=0,
            prompt_lengths=[len(prompt)],
            gradient_checkpointing=True,
            media_inputs=[media],
        )
        loss = normalized_kl(
            result["nano_kl_numerators"], result["nano_kl_denominators"], settings=model.settings, world_size=1
        )
        loss.backward()
        assert torch.isfinite(loss)
        assert any(p.grad is not None and bool(p.grad.abs().max() > 0) for p in nano.parameters())
        assert all(p.grad is None or bool(p.grad.isfinite().all()) for p in nano.parameters())
        assert all(p.grad is None for p in teacher.parameters())
        assert all(p.grad is None for p in vision.parameters())
        nano.zero_grad(set_to_none=True)
        report["checks"].append(
            dict(
                modality=kind,
                anchors=len(blocks),
                sequence_tokens=len(sequence),
                loss=float(loss.detach()),
                backward_seconds=timestamp() - started,
                finite_nano_gradients=True,
                frozen_super_and_vision=True,
            )
        )
        print(report["checks"][-1], flush=True)
    assert versions == [p._version for p in teacher.parameters()]
    report.update(status="passed", peak_allocated_bytes=torch.cuda.max_memory_allocated())
    (args.rollout_directory / "packed-replay-report.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
