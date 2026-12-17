"""Exclude prompts exceeding the configured context, without truncating media/text."""

import argparse
import asyncio
import json
import multiprocessing
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
from pathlib import Path

from omegaconf import OmegaConf

from .data import file_hash

_processor = _config = _media_root = _media_path_prefix = None


def _initialize(config, media_root, media_path_prefix=None):
    import torch
    from transformers import AutoProcessor

    global _processor, _config, _media_root, _media_path_prefix
    torch.set_num_threads(1)
    _processor = AutoProcessor.from_pretrained(config["actor_rollout_ref"]["model"]["path"], local_files_only=True)
    _config, _media_root, _media_path_prefix = config["data"], media_root, media_path_prefix


def _remap_media_paths(messages, *, media_root, media_path_prefix=None):
    """Optionally resolve one caller-selected absolute path prefix under a root."""
    messages = deepcopy(messages)
    if media_path_prefix is None:
        return messages
    if not Path(media_path_prefix).is_absolute():
        raise ValueError("media_path_prefix must be an absolute directory")
    prefix = str(media_path_prefix).rstrip("/") + "/"
    for message in messages:
        for part in message.get("content", []):
            if part.get("type") not in {"image", "image_url", "video"}:
                continue
            for key in ("image", "image_url", "video"):
                value = part.get(key)
                if isinstance(value, str) and value.startswith(prefix):
                    part[key] = str(Path(media_root) / value.lstrip("/"))
    return messages


def _decode_media(messages):
    from .dataset import CosmosDataset

    messages = _remap_media_paths(messages, media_root=_media_root, media_path_prefix=_media_path_prefix)
    return asyncio.run(
        CosmosDataset.process_vision_info(
            messages,
            image_patch_size=_processor.image_processor.patch_size,
            config=_config,
        )
    )


def _measure(lines):
    rows = [json.loads(line) for line in lines]
    texts = [
        _processor.apply_chat_template(
            row["messages"], tokenize=False, add_generation_prompt=True, **_config.get("apply_chat_template_kwargs", {})
        )
        for row in rows
    ]
    lengths = [None] * len(rows)
    text_indices = []
    for i, row in enumerate(rows):
        has_media = any(
            part.get("type") in {"image", "image_url", "video"}
            for message in row["messages"]
            for part in message.get("content", [])
        )
        if not has_media:
            text_indices.append(i)
            continue
        try:
            images, videos = _decode_media(row["messages"])
            if videos:
                frames, metadata = map(list, zip(*videos, strict=True))
            else:
                frames = metadata = None
            encoded = _processor(
                text=[texts[i]],
                images=images,
                videos=frames,
                video_metadata=metadata,
                return_tensors=None,
                do_sample_frames=False,
            )
            lengths[i] = len(encoded["input_ids"][0])
        except Exception as error:
            raise RuntimeError(f"Media preprocessing failed for source_row_id={row['source_row_id']}") from error
    if text_indices:
        encoded = _processor(text=[texts[i] for i in text_indices], return_tensors=None)
        for i, ids in zip(text_indices, encoded["input_ids"], strict=True):
            lengths[i] = len(ids)
    return lengths


def _batches(path, size):
    with path.open() as stream:
        batch = []
        for line in stream:
            batch.append(line)
            if len(batch) == size:
                yield batch
                batch = []
        if batch:
            yield batch


def _measured_batches(path, size, executor, workers):
    pending = deque()
    for lines in _batches(path, size):
        if executor is None:
            yield lines, _measure(lines)
            continue
        pending.append((lines, executor.submit(_measure, lines)))
        if len(pending) >= workers * 2:
            batch, result = pending.popleft()
            yield batch, result.result()
    while pending:
        batch, result = pending.popleft()
        yield batch, result.result()


def filter_manifests(config, output, *, media_root, media_path_prefix=None, workers=8, batch_size=64):
    source = Path(config["cosmos"]["split_directory"])
    output = Path(output)
    output.mkdir(exist_ok=False, parents=True)
    report = json.loads((source / "report.json").read_text())
    limit = min(config["data"]["max_prompt_length"], config["actor_rollout_ref"]["rollout"]["max_model_len"] - 1)
    details = dict(
        max_prompt_tokens=limit,
        media_root=str(media_root),
        media_path_prefix=media_path_prefix,
        parent_split=str(source),
        parent_report_sha256=file_hash(source / "report.json"),
        processor=config["actor_rollout_ref"]["model"]["path"],
        config=config["data"],
        splits={},
    )
    executor = (
        ProcessPoolExecutor(
            max_workers=workers,
            mp_context=multiprocessing.get_context("spawn"),
            initializer=_initialize,
            initargs=(config, str(media_root), media_path_prefix),
        )
        if workers
        else None
    )
    if executor is None:
        _initialize(config, str(media_root), media_path_prefix)
    try:
        with (output / "exclusions.jsonl").open("w") as exclusions:
            for split in ("train", "evaluation"):
                counts = dict(input=0, kept=0, excluded=0)
                path = source / f"{split}.jsonl"
                if file_hash(path) != report["outputs"][path.name]:
                    raise ValueError(f"Source manifest changed: {path}")
                with (output / path.name).open("w") as target:
                    for lines, lengths in _measured_batches(path, batch_size, executor, workers):
                        for line, length in zip(lines, lengths, strict=True):
                            counts["input"] += 1
                            if length <= limit:
                                target.write(line)
                                counts["kept"] += 1
                            else:
                                row = json.loads(line)
                                exclusions.write(
                                    json.dumps(
                                        dict(
                                            split=split,
                                            source_row_id=row["source_row_id"],
                                            source_id=row.get("source_id"),
                                            prompt_hash=row["prompt_hash"],
                                            prompt_tokens=length,
                                            reason="overlength_prompt",
                                        )
                                    )
                                    + "\n"
                                )
                                counts["excluded"] += 1
                        if counts["input"] % (batch_size * 100) == 0:
                            print(split, counts, flush=True)
                if counts["input"] != report["counts"][split] or not counts["kept"]:
                    raise ValueError(f"Invalid filtered split counts: {split}: {counts}")
                details["splits"][split] = counts
                print(split, counts, flush=True)
    finally:
        if executor is not None:
            executor.shutdown(wait=True, cancel_futures=True)
    report["context_filter"] = details
    report["counts"] = {split: counts["kept"] for split, counts in details["splits"].items()}
    report["outputs"] = {
        name: file_hash(output / name) for name in ("train.jsonl", "evaluation.jsonl", "exclusions.jsonl")
    }
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True, help="Resolved training YAML")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--media-root", type=Path, required=True)
    parser.add_argument("--media-path-prefix", help="Absolute media path prefix to remap under --media-root")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    config = OmegaConf.to_container(OmegaConf.load(args.config), resolve=True, throw_on_missing=True)
    report = filter_manifests(
        config, args.output, media_root=args.media_root, media_path_prefix=args.media_path_prefix, workers=args.workers
    )
    print(json.dumps(report["context_filter"], indent=2), flush=True)


if __name__ == "__main__":
    main()
