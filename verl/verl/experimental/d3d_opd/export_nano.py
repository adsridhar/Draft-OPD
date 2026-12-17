"""Export only trained Nano tensors from a one-dimensional FSDP checkpoint."""

import argparse
import json
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.distributed.tensor import DTensor


def merge_parameter(shards, shape, dim):
    if dim is None:
        if any(not torch.equal(shards[0], shard) for shard in shards[1:]):
            raise ValueError("replicated Nano tensors differ across ranks")
        merged = shards[0].clone()
    else:
        merged = torch.cat(shards, dim=dim)
    if tuple(merged.shape) != tuple(shape):
        raise ValueError(f"merged shape {merged.shape} differs from {shape}")
    return merged.contiguous()


def export_nano(checkpoint, template, output, workers=4):
    checkpoint, template, output = map(Path, (checkpoint, template, output))
    world_size = json.loads((checkpoint / "fsdp_config.json").read_text())["world_size"]
    output.mkdir(parents=True, exist_ok=False)

    def load_rank(rank):
        state = torch.load(
            checkpoint / f"model_world_size_{world_size}_rank_{rank}.pt",
            map_location="cpu",
            weights_only=False,
            mmap=True,
        )
        nano = {}
        for name, value in state.items():
            if not name.startswith("draft_model."):
                continue
            if not isinstance(value, DTensor) or len(value.placements) != 1 or value.device_mesh.ndim != 1:
                raise ValueError(f"expected one-dimensional Nano DTensor: {name}")
            placement = value.placements[0]
            if not (placement.is_shard() or placement.is_replicate()):
                raise ValueError(f"unsupported placement: {placement}")
            nano[name.removeprefix("draft_model.")] = (
                value.to_local(),
                tuple(value.shape),
                placement.dim if placement.is_shard() else None,
            )
        if not nano:
            raise ValueError("checkpoint contains no Nano tensors")
        print(f"Loaded Nano rank {rank}", flush=True)
        return nano

    with ThreadPoolExecutor(max_workers=workers) as pool:
        ranks = list(pool.map(load_rank, range(world_size)))
    names = set(ranks[0])
    if any(set(rank) != names for rank in ranks):
        raise ValueError("Nano parameter keys differ across ranks")
    merged = {}
    for name in sorted(names):
        shape, dim = ranks[0][name][1:]
        if any(rank[name][1:] != (shape, dim) for rank in ranks):
            raise ValueError(f"Nano metadata differs across ranks: {name}")
        shards = [rank.pop(name)[0] for rank in ranks]
        merged[name] = merge_parameter(shards, shape, dim)
    for path in template.iterdir():
        if path.is_file() and (path.suffix in {".json", ".jinja", ".py", ".txt"}) and path.name != "resume.json":
            shutil.copy2(path, output / path.name)
    torch.save(merged, output / "pytorch_model.bin")
    report = dict(
        source_checkpoint=str(checkpoint.resolve()),
        source_world_size=world_size,
        parameter_tensors=len(merged),
        parameters=sum(t.numel() for t in merged.values()),
        dtype=sorted({str(t.dtype) for t in merged.values()}),
        optimizer_exported=False,
    )
    (output / "export.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--template", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    export_nano(args.checkpoint, args.template, args.output)
