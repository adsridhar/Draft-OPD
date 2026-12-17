import json
from types import SimpleNamespace

import pytest
from d3d_opd import filter_context as filtering
from d3d_opd.data import file_hash


def source(tmp_path):
    split = tmp_path / "source"
    split.mkdir()
    rows = [
        dict(
            source_row_id=i,
            prompt_hash="duplicate",
            test_tokens=n,
            messages=[dict(role="user", content=[dict(type="text", text="unchanged")])],
        )
        for i, n in enumerate((5, 6, 5, 4))
    ]
    for name, items in (("train", rows[:3]), ("evaluation", rows[3:])):
        (split / f"{name}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in items))
    report = dict(
        user_validated=True,
        source="remainder/unused.jsonl",
        duplicate_or_initialization_overlap_checks=False,
        counts=dict(train=3, evaluation=1),
        outputs={name: file_hash(split / name) for name in ("train.jsonl", "evaluation.jsonl")},
    )
    (split / "report.json").write_text(json.dumps(report))
    config = dict(
        cosmos=dict(split_directory=str(split)),
        data=dict(max_prompt_length=5),
        actor_rollout_ref=dict(model=dict(path="processor"), rollout=dict(max_model_len=8)),
    )
    return split, rows, config


def test_filter_preserves_rows_duplicates_and_provenance(tmp_path, monkeypatch):
    split, rows, config = source(tmp_path)
    monkeypatch.setattr(filtering, "_initialize", lambda *args: None)
    monkeypatch.setattr(filtering, "_measure", lambda lines: [json.loads(line)["test_tokens"] for line in lines])
    output = tmp_path / "filtered"
    report = filtering.filter_manifests(config, output, media_root="media", workers=0, batch_size=2)
    assert report["counts"] == dict(train=2, evaluation=1)
    assert not report["duplicate_or_initialization_overlap_checks"]
    assert report["source"] == "remainder/unused.jsonl"
    assert [json.loads(line) for line in (output / "train.jsonl").read_text().splitlines()] == [rows[0], rows[2]]
    excluded = json.loads((output / "exclusions.jsonl").read_text())
    assert excluded["source_row_id"] == 1 and excluded["prompt_tokens"] == 6
    assert report["context_filter"]["parent_report_sha256"] == file_hash(split / "report.json")
    assert all(file_hash(output / name) == digest for name, digest in report["outputs"].items())


def test_media_expansion_is_counted(monkeypatch):
    class Processor:
        image_processor = SimpleNamespace(patch_size=16)

        def apply_chat_template(self, messages, **kwargs):
            return messages[0]["content"][0]["text"]

        def __call__(self, *, text, images=None, **kwargs):
            return dict(input_ids=[[0] * (len(item.split()) + (8 if images else 0)) for item in text])

    monkeypatch.setattr(filtering, "_processor", Processor())
    monkeypatch.setattr(filtering, "_config", {})
    monkeypatch.setattr(filtering, "_decode_media", lambda messages: (["pixels"], None))
    rows = [
        dict(messages=[dict(content=[dict(type="text", text="two tokens"), dict(type="image")])]),
        dict(messages=[dict(content=[dict(type="text", text="three text tokens")])]),
    ]
    assert filtering._measure([json.dumps(row) for row in rows]) == [10, 3]


def test_changed_source_is_rejected(tmp_path, monkeypatch):
    split, _, config = source(tmp_path)
    monkeypatch.setattr(filtering, "_initialize", lambda *args: None)
    (split / "train.jsonl").write_text("changed\n")
    with pytest.raises(ValueError, match="Source manifest changed"):
        filtering.filter_manifests(config, tmp_path / "filtered", media_root="media", workers=0)


def test_preprocessing_errors_are_not_silently_excluded(tmp_path, monkeypatch):
    _, _, config = source(tmp_path)
    monkeypatch.setattr(filtering, "_initialize", lambda *args: None)

    def broken(lines):
        raise RuntimeError("decode failed")

    monkeypatch.setattr(filtering, "_measure", broken)
    output = tmp_path / "filtered"
    with pytest.raises(RuntimeError, match="decode failed"):
        filtering.filter_manifests(config, output, media_root="media", workers=0)
    assert not (output / "report.json").exists()


@pytest.mark.parametrize("prefix", ["/source/media", "/source/media/"])
def test_media_remapping_is_explicit_and_directory_bounded(prefix):
    messages = [dict(content=[
        dict(type="image", image="/source/media/image.png"),
        dict(type="video", video="/source/media/video.mp4"),
        dict(type="image_url", image_url="https://example.org/image.png"),
        dict(type="image", image="/source/media-other/image.png"),
        dict(type="image", image="relative/image.png"),
    ])]
    assert filtering._remap_media_paths(messages, media_root="/mounted") == messages
    mapped = filtering._remap_media_paths(messages, media_root="/mounted", media_path_prefix=prefix)
    assert mapped[0]["content"][0]["image"] == "/mounted/source/media/image.png"
    assert mapped[0]["content"][1]["video"] == "/mounted/source/media/video.mp4"
    assert mapped[0]["content"][2:] == messages[0]["content"][2:]
    assert messages[0]["content"][0]["image"] == "/source/media/image.png"


def test_relative_media_remapping_prefix_is_rejected():
    with pytest.raises(ValueError, match="absolute directory"):
        filtering._remap_media_paths([], media_root="/mounted", media_path_prefix="relative")
