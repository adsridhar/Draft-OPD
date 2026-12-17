import json
from types import SimpleNamespace

import pytest
import torch
from d3d_opd.data import canonical_prompt, prepare_validated_manifests
from d3d_opd.media import processed_media_inputs, serving_media


def test_validated_partition_keeps_media_and_duplicate_rows(tmp_path):
    row = {
        "id": "r",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "video", "video": "/media/a.mp4", "fps": 4},
                    {"type": "text", "text": "Describe."},
                ],
            },
            {"role": "assistant", "content": "original answer"},
        ],
    }
    source = tmp_path / "source.jsonl"
    source.write_text("\n".join(json.dumps(row) for _ in range(3)) + "\n")
    ids = tmp_path / "ids.json"
    ids.write_text("[7, 8, 9]")
    output = tmp_path / "split"
    report = prepare_validated_manifests(source, output, evaluation_size=1, seed=42, source_row_ids=ids)
    records = [
        json.loads(line)
        for name in ("train", "evaluation")
        for line in (output / f"{name}.jsonl").read_text().splitlines()
    ]
    assert len(records) == 3
    assert {row["source_row_id"] for row in records} == {7, 8, 9}
    assert all(len(row["messages"]) == 1 for row in records)
    assert all(row["messages"][0]["content"][0]["video"] == "/media/a.mp4" for row in records)
    assert report["user_validated"] and not report["duplicate_or_initialization_overlap_checks"]


def test_video_marker_in_validated_text_is_not_dropped():
    messages, reason = canonical_prompt(
        {"messages": [{"role": "user", "content": "Explain <video> HTML."}]}, allow_media=True
    )
    assert reason is None and messages[0]["content"][0]["text"] == "Explain <video> HTML."


@pytest.mark.parametrize(
    "kind,token,pixel,grid",
    [
        ("IMAGE", 29, "pixel_values", "image_grid_thw"),
        ("VIDEO", 28, "pixel_values_videos", "video_grid_thw"),
    ],
)
def test_serving_restores_placeholders_without_target_embeddings(kind, token, pixel, grid):
    item = SimpleNamespace(
        modality=SimpleNamespace(name=kind),
        pad_value=1000001,
        feature=torch.ones(4, 24),
        **{grid: torch.tensor([[1, 2, 2]])},
    )
    req = SimpleNamespace(
        origin_input_ids=[1, 27, 1000001, 26], output_ids=[3], multimodal_inputs=SimpleNamespace(mm_items=[item])
    )
    ids, media = serving_media(req, SimpleNamespace(image_token_id=29, video_token_id=28))
    assert ids == (1, 27, token, 26, 3)
    assert media[pixel].shape == (4, 24)
    item.feature = None
    with pytest.raises(ValueError, match="raw"):
        serving_media(req, SimpleNamespace(image_token_id=29, video_token_id=28))


def test_processed_pixels_do_not_retokenize_expanded_prompt():
    calls = []

    class Processor:
        def image_processor(self, **kwargs):
            calls.append(kwargs)
            return {"pixel_values": torch.ones(4, 24), "image_grid_thw": torch.tensor([[1, 2, 2]])}

        def video_processor(self, **kwargs):
            calls.append(kwargs)
            return {"pixel_values_videos": torch.ones(4, 24), "video_grid_thw": torch.tensor([[1, 2, 2]])}

    image, video = processed_media_inputs(Processor(), ["image"], [("frames", {"fps": 2})])
    assert image[0]["format"] == video[0]["format"] == "processor_output"
    assert "text" not in calls[0] and "text" not in calls[1]
    assert calls[1]["video_metadata"] == [{"fps": 2}]
    assert calls[1]["do_sample_frames"] is False
