"""Synthetic four-GPU FSDP2 update, full Nano sync and checkpoint restore.

Run with torchrun inside an existing allocation. Uses tiny native models and
the real verl engine/loss/checkpoint paths; it does not run Ray or SGLang HTTP.
"""

import argparse
import hashlib
import importlib.util
import json
import os
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import torch
import torch.distributed as dist
from tensordict import TensorDict
from training.model import D3DConfig, D3DForCausalLM
from training.train.model_utils import packed_draft_forward, prefill_clean_kv_cache
from transformers import Qwen3Config, Qwen3ForCausalLM

from verl.experimental.d3d_opd.loss import KLSettings
from verl.experimental.d3d_opd.replay import NanoReplayStudent
from verl.experimental.d3d_opd.trace import ProposalBlock
from verl.trainer.config import CheckpointConfig
from verl.trainer.distillation.losses import distillation_ppo_loss
from verl.utils import tensordict_utils as tu
from verl.utils.metric import AggregationType
from verl.workers.config import FSDPEngineConfig, FSDPOptimizerConfig, HFModelConfig
from verl.workers.engine.fsdp.transformer_impl import FSDPEngineWithLMHead


def tiny_models():
    kwargs = dict(
        vocab_size=32,
        hidden_size=16,
        intermediate_size=24,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        max_position_embeddings=128,
        pad_token_id=0,
        eos_token_id=31,
        tie_word_embeddings=False,
    )
    multimodal = os.environ.get("COSMOS_TEST_MM") == "1"
    config = D3DConfig(
        **kwargs, d3d_draft=True, mask_token_id=30, **({"cosmos3_mrope_section": [1, 1, 2]} if multimodal else {})
    )
    config._attn_implementation = "sdpa"
    if multimodal:
        from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

        teacher_config = Qwen3VLConfig(
            text_config=dict(kwargs, rope_scaling={"rope_type": "default", "mrope_section": [1, 1, 2]}),
            vision_config=dict(
                depth=1,
                hidden_size=16,
                intermediate_size=24,
                num_heads=2,
                out_hidden_size=16,
                patch_size=2,
                temporal_patch_size=2,
                spatial_merge_size=2,
                deepstack_visual_indexes=[0],
                num_position_embeddings=16,
            ),
            image_token_id=29,
            video_token_id=28,
            vision_start_token_id=27,
            vision_end_token_id=26,
        )
        teacher_config._attn_implementation = "sdpa"
        return D3DForCausalLM(config), Qwen3VLForConditionalGeneration(teacher_config)
    teacher_config = Qwen3Config(**kwargs)
    teacher_config._attn_implementation = "sdpa"
    return D3DForCausalLM(config), Qwen3ForCausalLM(teacher_config)


class TinyEngine(FSDPEngineWithLMHead):
    def _build_module(self):
        # Only checkpoint loading is replaced. FSDP, optimizer, loss, batch
        # preparation, tensor gathering and checkpoint persistence are real.
        torch.manual_seed(21)
        nano, teacher = tiny_models()
        vision = None
        if os.environ.get("COSMOS_TEST_MM") == "1":
            from copy import deepcopy

            from verl.experimental.d3d_opd.media import NanoVision

            vision = NanoVision(teacher.config, deepcopy(teacher.model.visual))
        model = NanoReplayStudent(
            nano,
            teacher,
            settings=KLSettings(1, 1, 1),
            prefill_clean_kv_cache=prefill_clean_kv_cache,
            packed_draft_forward=packed_draft_forward,
            vision=vision,
        )
        model.gradient_checkpointing_enable()
        return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank))
    assert dist.get_world_size() == 4
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_path = args.output_dir / "tiny-config"
    if rank == 0:
        _, teacher = tiny_models()
        teacher.config.architectures = [teacher.__class__.__name__]
        teacher.config.save_pretrained(config_path)
    dist.barrier()
    model_config = HFModelConfig(
        path=str(config_path),
        load_tokenizer=False,
        override_config=dict(
            attn_implementation="sdpa",
            verl_composed_nano_student=True,
            verl_nano_rejected_decay=1.0,
            verl_nano_blocks_per_prompt=128,
            verl_nano_block_seed=0,
        ),
    )
    engine = TinyEngine(
        model_config,
        FSDPEngineConfig(strategy="fsdp2", use_torch_compile=False),
        FSDPOptimizerConfig(lr=1e-3, total_training_steps=3),
        CheckpointConfig(),
    )
    engine.initialize()

    def snapshot():
        return {
            name: (tensor.full_tensor() if hasattr(tensor, "full_tensor") else tensor).detach().cpu().clone()
            for name, tensor in engine.module.state_dict().items()
        }

    initial = snapshot()
    prompt = [1, 2]
    media = {}
    if os.environ.get("COSMOS_TEST_MM") == "1" and rank in (1, 2):
        token = 29 if rank == 1 else 28
        prompt = [1, 27, token, 26, 2]
        media = {
            "pixel_values" if rank == 1 else "pixel_values_videos": torch.randn(4, 24, device=rank),
            "image_grid_thw" if rank == 1 else "video_grid_thw": torch.tensor([[1, 2, 2]], device=rank),
        }
    proposals = tuple(range(4, 19))
    accepted = [15, 0, 1, None][rank]
    sequence = prompt + [3]
    blocks = []
    for _ in range([128, 2, 1, 0][rank] if os.environ.get("COSMOS_TEST_PACKED") == "1" else int(accepted is not None)):
        block = ProposalBlock(
            str(rank),
            hashlib.sha256(json.dumps(prompt).encode()).hexdigest(),
            len(sequence) - 1,
            sequence[-1],
            proposals,
            accepted,
            25,
            accepted + 1,
            False,
            False,
            0,
        )
        blocks.append(block.to_dict())
        sequence += list(block.committed_tokens)
    ids = torch.tensor([sequence], device=rank)
    data = TensorDict(
        dict(
            input_ids=ids,
            attention_mask=torch.ones_like(ids),
            position_ids=torch.arange(len(sequence), device=rank)[None],
            prompts=torch.tensor([prompt], device=rank),
            loss_mask=torch.ones_like(ids),
        ),
        batch_size=[1],
    )
    tu.assign_non_tensor(
        data,
        nano_blocks=[blocks],
        nano_policy_version=0,
        nano_kl_settings=dict(accepted_weight=1, rejected_weight=1, rejected_decay=1),
        use_dynamic_bsz=False,
        micro_batch_size_per_gpu=1,
        multi_modal_inputs=[media],
    )
    loss_function = partial(
        distillation_ppo_loss,
        config=None,
        distillation_config=SimpleNamespace(distillation_loss=SimpleNamespace(use_nano_kl=True)),
    )
    with engine.train_mode():
        output = engine.train_batch(data, loss_function)
    assert torch.isfinite(torch.as_tensor(output["metrics"]["grad_norm"])).all()
    assert output["metrics"]["nano/optimizer_max_s"].aggregation == AggregationType.MAX
    updated = snapshot()
    assert any(
        not torch.equal(initial[name], value) for name, value in updated.items() if name.startswith("draft_model.")
    ), "Nano did not update"
    assert all(
        torch.equal(initial[name], value) for name, value in updated.items() if name.startswith("main_model.")
    ), "Super changed"

    root = Path(__file__).resolve().parents[3]
    spec = importlib.util.spec_from_file_location(
        "nano_weights", root / "sglang-dflash/python/sglang/srt/speculative/nano_weights.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    replica, _ = tiny_models()
    replica.to(device=rank, dtype=torch.bfloat16)
    transaction = module.NanoWeightUpdate(replica)
    tensors, _ = engine.get_per_tensor_param(trainable_only=True)
    for name, value in tensors:
        assert name.startswith("draft_model."), name
        transaction.apply([(name.removeprefix("draft_model."), value)])
    transaction.apply([], version=1)
    for name, value in replica.state_dict().items():
        torch.testing.assert_close(value.cpu(), updated["draft_model." + name].to(value.dtype), rtol=0, atol=0)
    checkpoint = str(args.output_dir / "checkpoint")
    engine.save_checkpoint(checkpoint, global_step=1)
    with engine.train_mode():
        engine.train_batch(data, loss_function)
    engine.load_checkpoint(checkpoint, del_local_after_load=False)
    restored = snapshot()
    for name, value in restored.items():
        torch.testing.assert_close(value, updated[name], rtol=0, atol=0)
    assert all(int(state["step"]) == 1 for state in engine.optimizer.state.values())
    if rank == 0:
        report = dict(
            status="passed",
            world_size=4,
            torch=torch.__version__,
            native_gradient_checkpointing=True,
            empty_rank=True,
            nano_updated=True,
            super_unchanged=True,
            full_nano_sync=True,
            policy_version=transaction.version,
            model_and_optimizer_restored=True,
            scope="tiny native models; no Ray or SGLang HTTP",
            mixed_text_image_video=os.environ.get("COSMOS_TEST_MM") == "1",
            packed_anchors=os.environ.get("COSMOS_TEST_PACKED") == "1",
        )
        (args.output_dir / "report.json").write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
