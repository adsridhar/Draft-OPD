"""Cosmos image/video decoding with an explicit bounded visual-token budget."""

from copy import deepcopy

from verl.utils.dataset.rl_dataset import RLHFDataset


class CosmosDataset(RLHFDataset):
    @classmethod
    async def process_vision_info(cls, messages, image_patch_size, config):
        from qwen_vl_utils import process_vision_info

        messages = deepcopy(messages)
        for message in messages:
            content = message.get("content")
            for part in content if isinstance(content, list) else []:
                if part.get("type") in {"image", "image_url"}:
                    part.setdefault("max_pixels", config.get("image_max_pixels", 262144))
                elif part.get("type") == "video":
                    part.setdefault("max_pixels", config.get("video_max_pixels", 2097152))
                    part.setdefault("total_pixels", config.get("video_total_pixels", 8388608))
                    part.setdefault("max_frames", config.get("video_max_frames", 32))
        return process_vision_info(messages, image_patch_size=image_patch_size, return_video_metadata=True)
