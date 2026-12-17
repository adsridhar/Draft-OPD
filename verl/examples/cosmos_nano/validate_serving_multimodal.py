"""Exercise the same decoded image/video API used by the verl agent loop."""

import argparse
import asyncio
import hashlib
import json
import time
from pathlib import Path

import torch
from PIL import Image
from sglang import Engine
from transformers import AutoProcessor

from verl.experimental.d3d_opd.media import processed_media_inputs
from verl.experimental.d3d_opd.trace import validate_sequence_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nano-checkpoint", required=True)
    parser.add_argument("--target-checkpoint", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-running-requests", type=int, default=1)
    parser.add_argument("--long-prompt-tokens", type=int, default=0)
    args = parser.parse_args()
    engine = Engine(
        model_path=args.target_checkpoint,
        speculative_algorithm="NANO",
        speculative_draft_model_path=args.nano_checkpoint,
        speculative_num_draft_tokens=16,
        attention_backend="flashinfer",
        mm_attention_backend="sdpa",
        trust_remote_code=True,
        context_length=16384,
        max_total_tokens=32768,
        max_running_requests=args.max_running_requests,
        chunked_prefill_size=1024,
        mem_fraction_static=0.4,
        disable_radix_cache=True,
        enable_memory_saver=True,
        enable_weights_cpu_backup=True,
        enable_draft_weights_cpu_backup=True,
    )
    processor = AutoProcessor.from_pretrained(args.target_checkpoint)
    report = dict(status="running", max_running_requests=args.max_running_requests, checks=[])
    requests = []
    try:
        for kind in ("image", "video"):
            image = Image.new("RGB", (64, 64), "red")
            video = torch.stack(
                [torch.zeros(3, 64, 64, dtype=torch.uint8), torch.full((3, 64, 64), 255, dtype=torch.uint8)]
            )
            metadata = dict(
                fps=2.0, frames_indices=[0, 1], total_num_frames=2, duration=1.0, video_backend="torchvision"
            )
            messages = [
                {"role": "user", "content": [{"type": kind}, {"type": "text", "text": "Describe what you see."}]}
            ]
            text = processor.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=True
            )
            kwargs = (
                dict(images=[image])
                if kind == "image"
                else dict(videos=[video], video_metadata=[metadata], do_sample_frames=False)
            )
            encoded = processor(text=[text], return_tensors="pt", **kwargs)
            prompt = encoded["input_ids"][0].tolist()
            images, videos = processed_media_inputs(
                processor, [image] if kind == "image" else None, [(video, metadata)] if kind == "video" else None
            )
            data = dict(image_data=images, video_data=videos)
            requests.append((kind, prompt, data))
            output = engine.generate(
                input_ids=prompt,
                sampling_params=dict(
                    temperature=0,
                    max_new_tokens=16,
                    custom_params=dict(
                        nano_policy_version=0, nano_prompt_hash=hashlib.sha256(json.dumps(prompt).encode()).hexdigest()
                    ),
                ),
                **data,
            )
            (args.output.parent / f"serving-{kind}-response.json").write_text(json.dumps(output, indent=2) + "\n")
            blocks = output["meta_info"].get("nano_blocks", [])
            validate_sequence_trace(prompt + output["output_ids"], blocks, prompt_length=len(prompt), policy_version=0)
            assert blocks
            report["checks"].append(
                dict(
                    modality=kind,
                    prompt_tokens=len(prompt),
                    blocks=len(blocks),
                    output=processor.tokenizer.decode(output["output_ids"]),
                    trace_reconstruction=True,
                )
            )
            print(report["checks"][-1], flush=True)
        if args.max_running_requests > 1:
            # Mix image/video requests with different caps to exercise request
            # completion and removal while other sequences keep decoding.
            async def concurrent_requests():
                return await asyncio.gather(
                    *[
                        engine.async_generate(
                            input_ids=prompt,
                            sampling_params=dict(
                                temperature=0,
                                max_new_tokens=cap,
                                custom_params=dict(
                                    nano_policy_version=0,
                                    nano_max_rounds=2,
                                    nano_prompt_hash=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                                ),
                            ),
                            **data,
                        )
                        for (_, prompt, data), cap in zip(requests * 2, (1, 16, 32, 48), strict=True)
                    ]
                )

            outputs = asyncio.get_event_loop().run_until_complete(concurrent_requests())
            for index, ((kind, prompt, _), output) in enumerate(zip(requests * 2, outputs, strict=True)):
                blocks = output["meta_info"].get("nano_blocks", [])
                assert len(blocks) <= 2
                validate_sequence_trace(
                    prompt + output["output_ids"], blocks, prompt_length=len(prompt), policy_version=0
                )
                path = args.output.parent / f"concurrent-{index}-response.json"
                path.write_text(json.dumps(output, indent=2) + "\n")
                report["checks"].append(
                    dict(modality=kind, concurrent=True, blocks=len(blocks), trace_reconstruction=True)
                )
            print("Concurrent image/video trace reconstruction passed", flush=True)
        prompt = processor.tokenizer.apply_chat_template(
            [
                {
                    "role": "user",
                    "content": "sample " * args.long_prompt_tokens
                    + "\nList the integers from 1 to 10000, one per line.",
                }
            ],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=True,
        )
        started = time.perf_counter()
        output = engine.generate(
            input_ids=prompt,
            sampling_params=dict(
                temperature=0,
                max_new_tokens=2049,
                ignore_eos=True,
                custom_params=dict(
                    nano_policy_version=0,
                    nano_max_rounds=128,
                    nano_prompt_hash=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                ),
            ),
        )
        elapsed = time.perf_counter() - started
        blocks = output["meta_info"].get("nano_blocks", [])
        validate_sequence_trace(prompt + output["output_ids"], blocks, prompt_length=len(prompt), policy_version=0)
        assert len(blocks) == 128 and blocks[-1]["capped"]
        (args.output.parent / "rounds128-response.json").write_text(json.dumps(output, indent=2) + "\n")
        (args.output.parent / "rounds128-prompt.json").write_text(json.dumps(prompt) + "\n")
        report["checks"].append(
            dict(
                modality="text",
                rounds=128,
                capped=True,
                trace_reconstruction=True,
                prompt_tokens=len(prompt),
                completion_tokens=len(output["output_ids"]),
                seconds=elapsed,
            )
        )
        print(report["checks"][-1], flush=True)
        report["status"] = "passed"
    finally:
        engine.shutdown()
        args.output.write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
