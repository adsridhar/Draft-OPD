"""Start one real-model Nano/Super server, validate traces, then stop it.

Functional smoke check only: short synthetic prompts, no optimizer or benchmark.
Only this script's server process group is terminated on exit.
"""

import argparse
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

import requests
from transformers import AutoTokenizer

from verl.experimental.d3d_opd.trace import validate_sequence_trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--nano-checkpoint", required=True)
    parser.add_argument("--target-checkpoint", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--port", type=int, default=31683)
    parser.add_argument("--check-weight-sync", action="store_true", help="Use GPU 1 for a native Nano sync reference")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    report = dict(status="running", scope="one GPU, short synthetic prompts; no training or benchmark")
    command = [
        sys.executable,
        "-m",
        "sglang.launch_server",
        "--model-path",
        args.target_checkpoint,
        "--speculative-algorithm",
        "NANO",
        "--speculative-draft-model-path",
        args.nano_checkpoint,
        "--speculative-num-draft-tokens",
        "16",
        "--tp-size",
        "1",
        "--host",
        "127.0.0.1",
        "--port",
        str(args.port),
        "--trust-remote-code",
        "--attention-backend",
        "flashinfer",
        "--mm-attention-backend",
        "sdpa",
        "--mem-fraction-static",
        "0.4",
        "--context-length",
        "1024",
        "--max-total-tokens",
        "4096",
        "--max-running-requests",
        "1",
        "--chunked-prefill-size",
        "1024",
        "--disable-radix-cache",
        "--enable-memory-saver",
        "--enable-weights-cpu-backup",
        "--enable-draft-weights-cpu-backup",
    ]
    report["server_command"] = command
    process = None
    base = f"http://127.0.0.1:{args.port}"
    try:
        with (args.output_dir / "server.log").open("w") as log:
            process = subprocess.Popen(command, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        deadline = time.monotonic() + 600
        while True:
            if process.poll() is not None:
                raise RuntimeError(f"server exited with {process.returncode}; see server.log")
            try:
                if requests.get(base + "/health", timeout=2).status_code == 200:
                    break
            except requests.RequestException:
                pass
            if time.monotonic() > deadline:
                raise TimeoutError("server startup exceeded 600 seconds")
            time.sleep(2)
        tokenizer = AutoTokenizer.from_pretrained(args.target_checkpoint, trust_remote_code=True)
        report["checks"] = []
        first_payload = first_ids = None
        for text, cap in (("What is 2 + 2?", 64), ("Name one primary color.", 32), ("Hello!", 1)):
            prompt = tokenizer.apply_chat_template(
                [{"role": "user", "content": text}],
                tokenize=True,
                add_generation_prompt=True,
                enable_thinking=True,
            )
            payload = dict(
                input_ids=prompt,
                return_logprob=False,
                sampling_params=dict(
                    temperature=0,
                    max_new_tokens=cap,
                    custom_params=dict(
                        nano_policy_version=0,
                        nano_prompt_hash=hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
                    ),
                ),
            )
            response = requests.post(base + "/generate", json=payload, timeout=180)
            response.raise_for_status()
            output = response.json()
            (args.output_dir / f"response-{len(report['checks'])}.json").write_text(json.dumps(output, indent=2) + "\n")
            meta = output["meta_info"]
            ids = output.get("output_ids")
            if ids is None:
                raise AssertionError("server response omitted output_ids needed to validate trace reconstruction")
            blocks = meta.get("nano_blocks", [])
            validate_sequence_trace(prompt + ids, blocks, prompt_length=len(prompt), policy_version=0)
            assert len(ids) <= cap
            if cap > 1:
                assert blocks, "missing proposal metadata"
            if first_payload is None:
                first_payload, first_ids = payload, ids
            report["checks"].append(
                dict(
                    prompt=text,
                    tokens=len(ids),
                    blocks=len(blocks),
                    text=tokenizer.decode(ids),
                    trace_reconstruction=True,
                )
            )
        # Exercise the actual colocated serving sleep/resume lifecycle.
        for endpoint in ("release_memory_occupation", "resume_memory_occupation"):
            response = requests.post(base + "/" + endpoint, json={"tags": ["kv_cache", "weights"]}, timeout=180)
            response.raise_for_status()
        response = requests.post(base + "/generate", json=first_payload, timeout=180)
        response.raise_for_status()
        assert response.json()["output_ids"] == first_ids, "sleep/resume changed greedy output"
        if args.check_weight_sync:
            check_weight_sync(args, base, first_payload, report)
        report.update(status="passed", serving_sleep_resume=True)
    except Exception:
        report.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=20)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2), flush=True)


def check_weight_sync(args, base, payload, report):
    import torch
    from sglang.srt.model_executor.model_runner import LocalSerializedTensor
    from sglang.srt.speculative.nano_worker import NanoWorker
    from sglang.srt.utils import MultiprocessingSerializer
    from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions
    from training.train.model_utils import load_draft_checkpoint, packed_draft_forward, prefill_clean_kv_cache

    torch.cuda.set_device(1)
    nano = load_draft_checkpoint(args.nano_checkpoint, dtype=torch.bfloat16, attn_implementation="sdpa")
    nano.to("cuda:1").eval().requires_grad_(False)
    # Change only this disposable reference; never save over the checkpoint.
    with torch.no_grad():
        nano.lm_head.weight[0].add_(0.25)
    monkey_patch_torch_reductions()

    def update(batch, version=None):
        logical = [
            (name, LocalSerializedTensor(values=[MultiprocessingSerializer.serialize(value.detach())]))
            for name, value in batch
        ]
        request = dict(
            serialized_named_tensors=[MultiprocessingSerializer.serialize(logical, output_str=True)],
            draft_model_only=True,
            load_format="direct",
            flush_cache=version is not None,
        )
        if version is not None:
            request["weight_version"] = str(version)
        response = requests.post(base + "/update_weights_from_tensor", json=request, timeout=180)
        response.raise_for_status()
        assert response.json().get("success"), response.text

    bucket, size, count = [], 0, 0
    for name, value in nano.named_parameters():
        bucket.append((name, value))
        size += value.numel() * value.element_size()
        count += 1
        if size >= 256 * 1024**2:
            update(bucket)
            bucket, size = [], 0
    if bucket:
        update(bucket)
    update([], version=1)
    payload["sampling_params"]["custom_params"]["nano_policy_version"] = 1
    response = requests.post(base + "/generate", json=payload, timeout=180)
    response.raise_for_status()
    output = response.json()
    (args.output_dir / "response-after-sync.json").write_text(json.dumps(output, indent=2) + "\n")
    sequence = payload["input_ids"] + output["output_ids"]
    blocks = output["meta_info"]["nano_blocks"]
    validate_sequence_trace(sequence, blocks, prompt_length=len(payload["input_ids"]), policy_version=1)
    reference = NanoWorker.__new__(NanoWorker)
    reference.nano, reference.device = nano, "cuda:1"
    reference.prefill, reference.denoise = prefill_clean_kv_cache, packed_draft_forward
    for block in blocks:
        expected = reference._propose(sequence[: block["anchor_offset"] + 1])[1:]
        assert expected == block["proposals"], "post-sync serving proposals differ from native Nano"
    assert blocks, "post-sync check needs at least one proposal block"
    report.update(
        full_http_sync=True,
        synced_parameter_tensors=count,
        post_sync_native_proposals_equal=True,
        synced_policy_version=1,
        disposable_reference_lm_head_perturbation=0.25,
    )


if __name__ == "__main__":
    main()
