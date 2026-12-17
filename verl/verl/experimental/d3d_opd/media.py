"""Native Nano vision conditioning, shared by replay and serving.

Nano and Super have different vision projection widths. Share decoded pixels,
never Super's projected embeddings. Frozen encoders remain replicated so mixed
text/image/video ranks do not introduce conditional FSDP collectives.
"""

import inspect
import json
from dataclasses import dataclass, replace
from pathlib import Path

import torch

MEDIA_KEYS = {"pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw"}


def processed_media_inputs(processor, images=None, videos=None):
    """Keep already-expanded prompt IDs; send pixels without retokenizing them."""
    image_data = video_data = None
    if images:
        image_data = [{"format": "processor_output", **processor.image_processor(images=images, return_tensors="pt")}]
    if videos:
        frames, metadata = zip(*videos, strict=True)
        video_data = [
            {
                "format": "processor_output",
                **processor.video_processor(
                    videos=list(frames), video_metadata=list(metadata), do_sample_frames=False, return_tensors="pt"
                ),
            }
        ]
    return image_data, video_data


class NanoVision(torch.nn.Module):
    """Native frozen vision conditioning adapted to the serving fork's TF4 API.

    D3D's current FrozenCosmosVision requires TF5-only position helpers. Keep
    its conditioning semantics using the installed HF encoder/RoPE methods.
    """

    def __init__(self, config, visual):
        super().__init__()
        self.config, self.visual = config, visual
        self.eval().requires_grad_(False)

    @classmethod
    def load(cls, path, *, dtype, device):
        from safetensors import safe_open
        from transformers import AutoConfig
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLVisionModel

        config = AutoConfig.from_pretrained(path)
        config.vision_config._attn_implementation = "sdpa"
        visual = Qwen3VLVisionModel(config.vision_config)
        index = json.loads((Path(path) / "model.safetensors.index.json").read_text())["weight_map"]
        weights = {}
        for shard in sorted({value for key, value in index.items() if key.startswith("model.visual.")}):
            with safe_open(Path(path) / shard, framework="pt", device="cpu") as handle:
                for key in handle.keys():
                    if key.startswith("model.visual."):
                        weights[key.removeprefix("model.visual.")] = handle.get_tensor(key)
        visual.load_state_dict(weights, strict=True, assign=True)
        return cls(config, visual.to(device=device, dtype=dtype))

    def get_vision_position_ids(self, *args, **kwargs):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

        return Qwen3VLModel.get_vision_position_ids(self, *args, **kwargs)

    @torch.no_grad()
    def prepare_batch(self, batch):
        from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLModel

        ids, media = batch.clean_input_ids, batch.media_inputs
        rope_kwargs = {key: media[key] for key in ("image_grid_thw", "video_grid_thw") if key in media}
        if "mm_token_type_ids" in inspect.signature(Qwen3VLModel.get_rope_index).parameters:
            types = torch.zeros_like(ids)
            types[ids == self.config.image_token_id] = 1
            types[ids == self.config.video_token_id] = 2
            rope_kwargs["mm_token_type_ids"] = types
        positions, delta = Qwen3VLModel.get_rope_index(self, ids, **rope_kwargs)
        kwargs = {"position_ids": positions}
        mask = (ids == self.config.image_token_id) | (ids == self.config.video_token_id)
        if mask.any():
            joint = torch.empty(
                int(mask.sum()), self.config.text_config.hidden_size, device=ids.device, dtype=self.visual.dtype
            )
            layers = [torch.empty_like(joint) for _ in self.config.vision_config.deepstack_visual_indexes]
            for token, pixel, grid in (
                (self.config.image_token_id, "pixel_values", "image_grid_thw"),
                (self.config.video_token_id, "pixel_values_videos", "video_grid_thw"),
            ):
                if pixel not in media:
                    if (ids == token).any():
                        raise ValueError("missing pixels for Nano vision placeholders")
                    continue
                encoded = self.visual(media[pixel].to(self.visual.dtype), grid_thw=media[grid])
                features, deepstack = (
                    encoded if isinstance(encoded, tuple) else (encoded.pooler_output, encoded.deepstack_features)
                )
                selected = (ids == token)[mask]
                if features.shape[0] != int(selected.sum()):
                    raise ValueError("Nano vision feature/placeholder count differs")
                joint[selected] = features.to(joint.dtype)
                for output, value in zip(layers, deepstack, strict=True):
                    output[selected] = value.to(output.dtype)
            kwargs.update(visual_embeds=joint, visual_pos_masks=mask, deepstack_visual_embeds=layers)
        return replace(batch, position_ids=batch.position_ids + delta, clean_model_kwargs=kwargs)


@dataclass
class VisionBatch:
    clean_input_ids: torch.Tensor
    media_inputs: dict
    position_ids: torch.Tensor
    clean_model_kwargs: dict | None = None


def repeat_media(media, count, device):
    return {
        key: torch.cat([value.to(device)] * count, dim=0)
        for key, value in (media or {}).items()
        if key in MEDIA_KEYS and value is not None
    }


@torch.no_grad()
def prepare_nano_media(vision, clean_ids, positions, media):
    if not media:
        return {}, positions
    if vision is None:
        raise ValueError("Nano media requires its original frozen vision encoder")
    # A training microbatch is one prompt; selected blocks repeat that prompt.
    if not torch.equal(clean_ids, clean_ids[:1].expand_as(clean_ids)):
        raise ValueError("multimodal Nano requires one prompt per training microbatch")
    first = vision.prepare_batch(VisionBatch(clean_ids[:1], repeat_media(media, 1, clean_ids.device), positions[:1]))
    count = clean_ids.shape[0]
    kwargs = first.clean_model_kwargs
    if count > 1:
        kwargs = dict(kwargs)
        kwargs["position_ids"] = kwargs["position_ids"].expand(-1, count, -1)
        if "visual_embeds" in kwargs:
            kwargs["visual_embeds"] = torch.cat([kwargs["visual_embeds"]] * count)
            kwargs["visual_pos_masks"] = kwargs["visual_pos_masks"].expand(count, -1)
            kwargs["deepstack_visual_embeds"] = [
                torch.cat([layer] * count) for layer in kwargs["deepstack_visual_embeds"]
            ]
    delta = first.position_ids - positions[:1]
    return kwargs, positions + delta


def serving_media(req, config):
    """Restore hashed SGLang media placeholders and collect original pixels."""
    prompt = list(req.origin_input_ids)
    media = {}
    inputs = req.multimodal_inputs
    if inputs is None:
        return tuple(prompt) + tuple(req.output_ids), media
    for item in inputs.mm_items:
        kind = item.modality.name
        if kind in {"IMAGE", "MULTI_IMAGES"}:
            pixel, grid, token = "pixel_values", "image_grid_thw", config.image_token_id
        elif kind == "VIDEO":
            pixel, grid, token = "pixel_values_videos", "video_grid_thw", config.video_token_id
        else:
            raise ValueError(f"unsupported Nano modality: {kind}")
        if item.feature is None:
            raise ValueError("Nano requires raw image/video pixels, not target embeddings")
        media.setdefault(pixel, []).append(item.feature)
        media.setdefault(grid, []).append(getattr(item, grid))
        prompt = [token if value == item.pad_value else value for value in prompt]
    return tuple(prompt) + tuple(req.output_ids), {key: torch.cat(values) for key, values in media.items()}
