"""Deterministic prompt manifests; original source records remain untouched.

Run with ``python -m verl.experimental.d3d_opd.data --help``. All initialization
stages must be supplied as prompt JSONL files, including the later LLaVA stage.
This utility does not infer a checkpoint's training lineage from its filename.
"""

import argparse
import hashlib
import json
import random
import sqlite3
import tempfile
from collections import Counter
from pathlib import Path


def canonical_prompt(row, *, allow_media=False):
    """Use D3D's last-assistant split while rejecting media/unknown schemas."""
    if any(row.get(key) for key in ("image", "images", "video", "videos", "audio", "audios")):
        return None, "media"
    messages = row.get("messages") or row.get("conversations")
    if not isinstance(messages, list) or not messages:
        return None, "unsupported_prompt"
    normalized = []
    for message in messages:
        if not isinstance(message, dict):
            return None, "unsupported_prompt"
        role = message.get("role", message.get("from"))
        role = {"human": "user", "gpt": "assistant"}.get(role, role)
        content = message.get("content", message.get("value"))
        if isinstance(content, list):
            allowed = {"text", "image", "image_url", "video"} if allow_media else {"text"}
            if any(not isinstance(part, dict) or part.get("type") not in allowed for part in content):
                return None, "media"
            if not allow_media:
                content = "".join(part.get("text", "") for part in content)
            else:
                content = [{k: v for k, v in part.items() if v is not None} for part in content]
                for part in content:
                    if part["type"] == "image_url":
                        value = part.pop("image_url")
                        part.update(type="image", image=value["url"] if isinstance(value, dict) else value)
        if not isinstance(content, (str, list)) or role not in {"system", "user", "assistant"}:
            return None, "unsupported_prompt"
        if not allow_media and isinstance(content, str) and any(
            marker in content for marker in ("<image>", "<video>", "<|image_pad|>", "<|video_pad|>")
        ):
            return None, "media"
        if allow_media and isinstance(content, str):
            content = [{"type": "text", "text": content}]
        item = {"role": role, "content": content}
        if message.get("reasoning_content"):
            item["reasoning_content"] = message["reasoning_content"]
        normalized.append(item)
    # Original final responses are never supplied as OPD training targets.
    assistants = [i for i, message in enumerate(normalized) if message["role"] == "assistant"]
    if normalized[-1]["role"] == "assistant" and assistants:
        normalized = normalized[: assistants[-1]]
    if not normalized or normalized[-1]["role"] != "user" or not normalized[-1]["content"]:
        return None, "empty_prompt"
    if isinstance(normalized[-1]["content"], str) and not normalized[-1]["content"].strip():
        return None, "empty_prompt"
    return normalized, None


def prepare_validated_manifests(source, output, *, evaluation_size, seed, source_row_ids):
    """Partition user-validated rows without deduplication or overlap auditing."""
    mapping = json.loads(Path(source_row_ids).read_text())
    if not 0 < evaluation_size < len(mapping):
        raise ValueError("evaluation size must leave at least one training row")
    evaluation = set(random.Random(seed).sample(range(len(mapping)), evaluation_size))
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    with (
        Path(source).open() as stream,
        (output / "train.jsonl").open("x") as train,
        (output / "evaluation.jsonl").open("x") as valid,
    ):
        for index, line in enumerate(stream):
            row = json.loads(line)
            prompt, reason = canonical_prompt(row, allow_media=True)
            if reason:
                raise ValueError(f"unsupported validated row {index}: {reason}")
            split = "evaluation" if index in evaluation else "train"
            record = dict(
                messages=prompt,
                prompt_hash=prompt_hash(prompt),
                source_row_id=mapping[index],
                source_id=str(row.get("id", index)),
                data_source=str(row.get("dataset", "cosmos")),
            )
            (valid if split == "evaluation" else train).write(json.dumps(record, ensure_ascii=False) + "\n")
            counts[split] += 1
    if sum(counts.values()) != len(mapping):
        raise ValueError("source row mapping length differs from source")
    report = dict(
        user_validated=True,
        source=str(Path(source).resolve()),
        seed=seed,
        counts=dict(counts),
        duplicate_or_initialization_overlap_checks=False,
        source_row_mapping_sha256=file_hash(source_row_ids),
        outputs={name: file_hash(output / name) for name in ("train.jsonl", "evaluation.jsonl")},
    )
    (output / "report.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def prompt_hash(prompt):
    return hashlib.sha256(
        json.dumps(prompt, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def file_hash(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prepare_manifests(
    source, initialization_prompts, output, *, evaluation_size, train_size, seed, source_row_ids=None
):
    """Deduplicate before selecting disjoint splits; log every exclusion row ID.

    Source row IDs are zero-based physical JSONL line numbers. Input files are
    never modified. The caller must attest that initialization_prompts covers
    every training stage of the chosen checkpoint.
    """
    if evaluation_size <= 0 or train_size <= 0 or not initialization_prompts:
        raise ValueError("positive split sizes and every initialization stage are required")
    row_mapping = json.loads(Path(source_row_ids).read_text()) if source_row_ids else None
    if row_mapping is not None and (
        not isinstance(row_mapping, list)
        or any(type(value) is not int or value < 0 for value in row_mapping)
        or len(set(row_mapping)) != len(row_mapping)
    ):
        raise ValueError("source row mapping must contain unique nonnegative base-corpus row IDs")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    counts = Counter()
    provenance = {
        "source": str(Path(source).resolve()),
        "source_sha256": file_hash(source),
        "seed": seed,
        "row_id_convention": "zero-based JSONL physical line",
        "initialization": [],
    }
    if source_row_ids:
        provenance["source_row_mapping"] = {
            "path": str(Path(source_row_ids).resolve()),
            "sha256": file_hash(source_row_ids),
        }
        provenance["row_id_convention"] = "base-corpus row IDs from mapping; source_line is zero-based JSONL line"
    # SQLite bounds memory even when all 2.4 million source prompts are distinct.
    with tempfile.TemporaryDirectory(prefix="nano-opd-data-") as temporary:
        with sqlite3.connect(str(Path(temporary) / "prompts.sqlite")) as db:
            db.execute("CREATE TABLE excluded (hash TEXT PRIMARY KEY)")
            db.execute("CREATE TABLE candidates (hash TEXT PRIMARY KEY, row_id INTEGER, prompt TEXT, source_id TEXT)")
            for path in initialization_prompts:
                stage_counts = Counter()
                with Path(path).open() as stream:
                    for line in stream:
                        prompt, reason = canonical_prompt(json.loads(line))
                        stage_counts[reason or "text"] += 1
                        if prompt is not None:
                            db.execute("INSERT OR IGNORE INTO excluded VALUES (?)", (prompt_hash(prompt),))
                provenance["initialization"].append(
                    {"path": str(Path(path).resolve()), "sha256": file_hash(path), "counts": dict(stage_counts)}
                )
            with Path(source).open() as stream, (output / "exclusions.jsonl").open("x") as exclusions:
                for row_id, line in enumerate(stream):
                    if row_mapping is not None and row_id >= len(row_mapping):
                        raise ValueError("source row mapping is shorter than the source")
                    counts["source_rows"] += 1
                    row = json.loads(line)
                    prompt, reason = canonical_prompt(row)
                    digest = prompt_hash(prompt) if prompt is not None else None
                    if reason is None:
                        if db.execute("SELECT 1 FROM excluded WHERE hash=?", (digest,)).fetchone():
                            reason = "initialization_overlap"
                        else:
                            inserted = db.execute(
                                "INSERT OR IGNORE INTO candidates VALUES (?, ?, ?, ?)",
                                (digest, row_id, json.dumps(prompt, ensure_ascii=False), row.get("id")),
                            )
                            if inserted.rowcount == 0:
                                reason = "duplicate_prompt"
                    if reason:
                        counts[reason] += 1
                        exclusions.write(
                            json.dumps(
                                {
                                    "source_row_id": row_mapping[row_id] if row_mapping is not None else row_id,
                                    "source_line": row_id,
                                    "source_id": row.get("id"),
                                    "prompt_hash": digest,
                                    "reason": reason,
                                }
                            )
                            + "\n"
                        )
            eligible = db.execute("SELECT COUNT(*) FROM candidates").fetchone()[0]
            if row_mapping is not None and len(row_mapping) != counts["source_rows"]:
                raise ValueError("source row mapping length differs from the source")
            if eligible < train_size + evaluation_size:
                raise ValueError(f"only {eligible} eligible prompts for requested split sizes")
            row_ids = [row[0] for row in db.execute("SELECT row_id FROM candidates ORDER BY row_id")]
            random.Random(seed).shuffle(row_ids)
            assignments = [
                (row_id, "evaluation" if i < evaluation_size else "train")
                for i, row_id in enumerate(row_ids[: evaluation_size + train_size])
            ]
            db.execute("CREATE TABLE selected (row_id INTEGER PRIMARY KEY, split TEXT)")
            db.executemany("INSERT INTO selected VALUES (?, ?)", assignments)
            for split in ("train", "evaluation"):
                with (output / f"{split}.jsonl").open("x") as target:
                    for digest, row_id, prompt, source_id in db.execute(
                        "SELECT hash, candidates.row_id, prompt, source_id FROM candidates JOIN selected "
                        "USING (row_id) WHERE split=? ORDER BY candidates.row_id",
                        (split,),
                    ):
                        target.write(
                            json.dumps(
                                {
                                    "source_row_id": row_mapping[row_id] if row_mapping is not None else row_id,
                                    "source_line": row_id,
                                    "source_id": source_id,
                                    "prompt_hash": digest,
                                    "messages": json.loads(prompt),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
            counts.update(
                eligible_unique=eligible,
                train=train_size,
                evaluation=evaluation_size,
                eligible_unselected=eligible - train_size - evaluation_size,
            )
    provenance["counts"] = dict(counts)
    provenance["outputs"] = {
        name: file_hash(output / name) for name in ("train.jsonl", "evaluation.jsonl", "exclusions.jsonl")
    }
    (output / "report.json").write_text(json.dumps(provenance, indent=2) + "\n")
    return provenance


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--source-row-ids", help="JSON row-ID mapping when the source is a preselected subset")
    parser.add_argument(
        "--initialization-prompts",
        required=True,
        action="append",
        help="repeat for every initialization stage; supply actual consumed prompts",
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--evaluation-size", type=int, required=True)
    parser.add_argument("--train-size", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    print(
        json.dumps(
            prepare_manifests(
                args.source,
                args.initialization_prompts,
                args.output,
                evaluation_size=args.evaluation_size,
                train_size=args.train_size,
                seed=args.seed,
                source_row_ids=args.source_row_ids,
            ),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
