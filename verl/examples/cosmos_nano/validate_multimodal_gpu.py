"""Real Nano/Super image/video replay and backward, without an optimizer."""

import argparse
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import torch
from PIL import Image
from training.train.model_utils import (
    load_draft_checkpoint,
    packed_draft_forward,
    prefill_clean_kv_cache,
    teacher_logits_at_positions,
)
from training.train.teacher import load_cosmos_teacher
from transformers import AutoProcessor

from verl.experimental.d3d_opd.loss import KLSettings, normalized_kl
from verl.experimental.d3d_opd.media import MEDIA_KEYS, NanoVision, prepare_nano_media
from verl.experimental.d3d_opd.replay import NanoReplayStudent
from verl.experimental.d3d_opd.trace import ProposalBlock


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nano-checkpoint", required=True)
    parser.add_argument("--target-checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    nano = load_draft_checkpoint(args.nano_checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa").to(device)
    vision = NanoVision.load(nano.config.cosmos3_source, dtype=torch.bfloat16, device=device)
    processor = AutoProcessor.from_pretrained(nano.config.cosmos3_source)
    teacher = load_cosmos_teacher(
        args.target_checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa", device=device
    )
    versions = [p._version for p in teacher.parameters()]
    model = NanoReplayStudent(
        nano,
        teacher,
        settings=KLSettings(1, 1, 0.9),
        prefill_clean_kv_cache=prefill_clean_kv_cache,
        packed_draft_forward=packed_draft_forward,
        vision=vision,
    )
    model.gradient_checkpointing_enable()
    image = Image.new("RGB", (64, 64), "red")
    video = torch.stack([torch.zeros(3, 64, 64, dtype=torch.uint8), torch.full((3, 64, 64), 255, dtype=torch.uint8)])
    report = dict(status="running", checks=[])
    for kind in ("image", "video"):
        messages = [{"role": "user", "content": [{"type": kind}, {"type": "text", "text": "Describe what you see."}]}]
        text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=True)
        kwargs = (
            dict(images=[image])
            if kind == "image"
            else dict(
                videos=[video],
                video_metadata=[{"fps": 2.0, "frames_indices": [0, 1], "total_num_frames": 2}],
                do_sample_frames=False,
            )
        )
        encoded = processor(text=[text], return_tensors="pt", **kwargs).to(device)
        prompt = encoded["input_ids"][0].tolist()
        media = {key: value for key, value in encoded.items() if key in MEDIA_KEYS}
        with torch.no_grad():
            bootstrap = (
                teacher_logits_at_positions(
                    teacher,
                    encoded["input_ids"],
                    torch.tensor([len(prompt)], device=device),
                    torch.tensor([[len(prompt) - 1]], device=device),
                    torch.ones(1, 1, dtype=torch.bool, device=device),
                    model_kwargs=media,
                )
                .argmax(-1)
                .item()
            )
            prefix = prompt + [bootstrap]
            anchor = len(prefix) - 1
            ids = torch.tensor([prefix], device=device)
            positions = torch.arange(anchor, anchor + 16, device=device)[None]
            clean_kwargs, positions = prepare_nano_media(vision, ids, positions, media)
            cache = prefill_clean_kv_cache(
                nano, ids, torch.tensor([len(prefix)], device=device), clean_model_kwargs=clean_kwargs
            )
            draft = torch.full((1, 16), nano.config.mask_token_id, device=device, dtype=torch.long)
            draft[0, 0] = bootstrap
            keys = torch.arange(len(prefix) + 16, device=device)
            mask = ((keys < anchor) | (keys >= len(prefix)))[None, None, None].expand(1, 1, 16, -1)
            batch = SimpleNamespace(
                draft_input_ids=draft,
                anchor_positions=torch.tensor([[anchor]], device=device),
                attention_mask=mask,
                position_ids=positions,
                logit_keep_indices=torch.arange(1, 16, device=device),
            )
            proposals = (
                packed_draft_forward(nano, batch, clean_cache=cache, gradient_checkpointing=False)
                .logits[0]
                .argmax(-1)
                .tolist()
            )
            del cache
            branch = torch.tensor([prefix + proposals], device=device)
            target = (
                teacher_logits_at_positions(
                    teacher,
                    branch,
                    torch.tensor([branch.shape[1]], device=device),
                    torch.arange(anchor, anchor + 16, device=device)[None],
                    torch.ones(1, 16, dtype=torch.bool, device=device),
                    model_kwargs=media,
                )
                .argmax(-1)
                .tolist()
            )
            accepted = 0
            while accepted < 15 and proposals[accepted] == target[accepted]:
                accepted += 1
            correction = target[accepted]
            committed = proposals[:accepted] + [correction]
            eos = processor.tokenizer.eos_token_id in committed
            if eos:
                committed = committed[: committed.index(processor.tokenizer.eos_token_id) + 1]
        trace = ProposalBlock(
            kind,
            hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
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
        model.train()
        output = model(
            [prefix + committed],
            [[trace]],
            prompt_lengths=[len(prompt)],
            policy_version=0,
            gradient_checkpointing=True,
            media_inputs=[media],
        )
        loss = normalized_kl(
            output["nano_kl_numerators"], output["nano_kl_denominators"], settings=model.settings, world_size=1
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert any(p.grad is not None and bool(p.grad.abs().max() > 0) for p in nano.parameters())
        assert all(p.grad is None or bool(p.grad.isfinite().all()) for p in nano.parameters())
        assert all(p.grad is None for p in teacher.parameters())
        assert all(p.grad is None for p in vision.parameters())
        nano.zero_grad(set_to_none=True)
        report["checks"].append(
            dict(
                modality=kind,
                prompt_tokens=len(prompt),
                loss=float(loss.detach()),
                finite_nano_gradients=True,
                frozen_super_and_vision=True,
            )
        )
        print(report["checks"][-1], flush=True)
    assert versions == [p._version for p in teacher.parameters()]
    report.update(status="passed", peak_allocated_bytes=torch.cuda.max_memory_allocated(device))
    args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
