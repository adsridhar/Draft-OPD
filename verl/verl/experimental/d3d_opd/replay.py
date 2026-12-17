"""Recompute Nano masked blocks and Super distributions on the draft branch.

The D3D functions are supplied explicitly by the caller so the sibling checkout
can be packaged/mounted consistently on all workers. No sys.path mutation or
second SGLang installation is needed here.
"""

import time
from types import SimpleNamespace

import torch
from torch import nn

from .loss import exact_kl_sums, stream_weights
from .trace import BLOCK_SIZE, PROPOSAL_COUNT, ProposalBlock, select_blocks, validate_sequence_trace


def synchronized_time(device):
    if torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)
    return time.perf_counter()


def validate_plain_nano(config):
    if not getattr(config, "d3d_draft", False) or getattr(config, "model_type", None) != "qwen3":
        raise ValueError("the pilot requires a plain converted Qwen3-shaped D3D Nano")
    if (
        getattr(config, "selector_rank", 0)
        or getattr(config, "selector_type", "codebook") != "codebook"
        or getattr(config, "prediction_injection_layers", None)
        or getattr(config, "quantization_config", None)
    ):
        raise ValueError("selector, LiLiCorr, prediction injection and quantization are unsupported")
    if getattr(config, "fuse_cross_entropy", False):
        raise ValueError("Nano OPD requires differentiable full-vocabulary logits, not fused CE")


class NanoReplayStudent(nn.Module):
    """Native denoising forwards with frozen, shifted teacher branch scoring.

    All anchors of one prompt share a detached clean-prefix cache. Independent
    packed branches preserve rejected proposals without duplicating long prefixes.
    An empty rank executes one masked dummy block with the same forward count.
    """

    def __init__(
        self,
        draft_model,
        main_model,
        *,
        settings,
        prefill_clean_kv_cache,
        packed_draft_forward,
        blocks_per_prompt=None,
        block_seed=0,
        vision=None,
    ):
        super().__init__()
        validate_plain_nano(draft_model.config)
        self.draft_model = draft_model
        self.main_model = main_model.eval().requires_grad_(False)
        self.vision = vision
        self.settings = settings
        self.blocks_per_prompt = blocks_per_prompt
        self.block_seed = block_seed
        self.config = main_model.config
        self._no_split_modules = sorted(
            set(getattr(draft_model, "_no_split_modules", ())) | set(getattr(main_model, "_no_split_modules", ()))
        )
        self.prefill = prefill_clean_kv_cache
        self.draft_forward = packed_draft_forward

    def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None):
        from training.train.model_utils import enable_gradient_checkpointing

        # HF's generic checkpoint wrapper can drop past_key_value. Native D3D
        # preserves the detached clean-prefix KV during checkpoint recomputation.
        enable_gradient_checkpointing(self.draft_model)

    @classmethod
    def can_generate(cls):
        return False

    def get_input_embeddings(self):
        return self.draft_model.get_input_embeddings()

    def train(self, mode=True):
        super().train(mode)
        self.main_model.eval()
        if self.vision is not None:
            self.vision.eval()
        return self

    def forward(
        self,
        sequences,
        blocks,
        *,
        policy_version,
        gradient_checkpointing=False,
        use_cache=False,
        prompt_lengths=None,
        media_inputs=None,
    ):
        if len(sequences) != len(blocks):
            raise ValueError("sequences and block lists must have equal lengths")
        if len(sequences) != 1:
            raise ValueError("packed Nano replay requires one prompt per training microbatch")
        rows = []
        for sample_index, (sequence, sample_blocks) in enumerate(zip(sequences, blocks, strict=True)):
            sequence = tuple(sequence)
            if prompt_lengths is not None:
                validate_sequence_trace(
                    sequence, sample_blocks, prompt_length=prompt_lengths[sample_index], policy_version=policy_version
                )
            if self.blocks_per_prompt is not None:
                sample_blocks = select_blocks(sample_blocks, limit=self.blocks_per_prompt, seed=self.block_seed)
            for block in sample_blocks:
                block = ProposalBlock.from_dict(block) if isinstance(block, dict) else block
                block.replay(sequence, policy_version=policy_version)
                rows.append((sequence, block))
        device = next(self.draft_model.parameters()).device
        mask_id = self.draft_model.config.mask_token_id
        valid_rows = len(rows)
        if not rows:
            # The dummy contributes zero to both streams, but retains a backward
            # graph and matches the prefill + denoising forwards on active ranks.
            rows = [
                (
                    (mask_id,),
                    SimpleNamespace(
                        anchor_offset=0, anchor=mask_id, proposals=(mask_id,) * PROPOSAL_COUNT, accepted_count=0
                    ),
                )
            ]
        block_count = len(rows)
        sequence = rows[0][0]
        clean_len = len(sequence)
        clean_ids = torch.tensor([sequence], dtype=torch.long, device=device)
        clean_lens = torch.tensor([clean_len], device=device)
        draft_ids = torch.full((block_count, BLOCK_SIZE), mask_id, dtype=torch.long, device=device)
        branch_ids = torch.empty_like(draft_ids)
        anchors = torch.tensor([block.anchor_offset for _, block in rows], device=device)
        for i, (_, block) in enumerate(rows):
            draft_ids[i, 0] = block.anchor
            branch_ids[i] = torch.tensor((block.anchor, *block.proposals), device=device)
        offsets = torch.arange(BLOCK_SIZE, device=device)
        absolute_positions = (anchors[:, None] + offsets).reshape(1, -1)
        from .media import prepare_nano_media, repeat_media

        started = synchronized_time(device)
        media = media_inputs[0] if media_inputs and valid_rows else None
        clean_kwargs, positions = prepare_nano_media(self.vision, clean_ids, absolute_positions, media)
        teacher_kwargs = repeat_media(media, 1, device)
        # Every packed block sees its own prefix and its own queries only.
        queries = torch.arange(block_count * BLOCK_SIZE, device=device)
        block_ids = queries // BLOCK_SIZE
        keys = torch.arange(clean_len, device=device)
        prefix_mask = keys[None, :] < anchors[block_ids, None]
        same_block = block_ids[:, None] == block_ids[None, :]
        nano_mask = torch.cat((prefix_mask, same_block), dim=-1)[None, None]
        teacher_mask = torch.cat((prefix_mask, same_block & (queries[None, :] <= queries[:, None])), dim=-1)
        keep = queries[queries % BLOCK_SIZE != 0]
        batch = SimpleNamespace(
            draft_input_ids=draft_ids.reshape(1, -1),
            anchor_positions=anchors[None],
            attention_mask=nano_mask,
            position_ids=positions,
            logit_keep_indices=keep,
        )
        with torch.no_grad():
            cache = self.prefill(
                self.draft_model,
                clean_ids,
                clean_lens,
                **({"clean_model_kwargs": clean_kwargs} if clean_kwargs else {}),
            )
            prefetched = synchronized_time(device)
            # Reuse the native HF teacher cache. Its clean pass conditions on
            # its OWN vision encoder; Nano's projected features are never shared.
            teacher_prefix = self.main_model(
                input_ids=clean_ids,
                attention_mask=torch.ones_like(clean_ids),
                use_cache=True,
                logits_to_keep=1,
                **teacher_kwargs,
            )
            teacher_cache = teacher_prefix.past_key_values
            teacher_positions = absolute_positions
            if getattr(self.main_model.config, "model_type", None) == "qwen3_vl":
                teacher_positions = absolute_positions[None].expand(3, -1, -1)
                teacher_positions = teacher_positions + teacher_prefix.rope_deltas
            additive_mask = torch.zeros_like(teacher_mask, dtype=next(self.main_model.parameters()).dtype)
            additive_mask.masked_fill_(~teacher_mask, torch.finfo(additive_mask.dtype).min)
            teacher_output = self.main_model(
                input_ids=branch_ids.reshape(1, -1),
                attention_mask=additive_mask[None, None],
                position_ids=teacher_positions,
                past_key_values=teacher_cache,
                use_cache=True,
                logits_to_keep=keep - 1,
            )
            teacher_logits = teacher_output.logits.reshape(block_count, PROPOSAL_COUNT, -1)
            del teacher_prefix, teacher_cache, teacher_output
        scored = synchronized_time(device)
        output = self.draft_forward(
            self.draft_model, batch, clean_cache=cache, gradient_checkpointing=gradient_checkpointing
        )
        denoised = synchronized_time(device)
        nano_logits = output.logits.reshape(block_count, PROPOSAL_COUNT, -1)
        accepted_counts = torch.tensor([block.accepted_count for _, block in rows], device=device)
        accepted, rejected = stream_weights(accepted_counts, settings=self.settings)
        if valid_rows == 0:
            accepted.zero_()
            rejected.zero_()
        numerators, denominators = exact_kl_sums(
            nano_logits, teacher_logits, accepted, rejected, settings=self.settings
        )
        return {
            "nano_kl_numerators": numerators,
            "nano_kl_denominators": denominators,
            "nano_teacher_device_seconds": numerators.new_tensor(scored - prefetched),
            "nano_draft_device_seconds": numerators.new_tensor(prefetched - started + denoised - scored),
        }


def build_nano_student(*, config, main_model_path, torch_dtype):
    from training.train.model_utils import (
        load_draft_checkpoint,
        packed_draft_forward,
        prefill_clean_kv_cache,
    )
    from training.train.teacher import load_cosmos_teacher

    from .loss import KLSettings

    draft_path = config.verl_nano_draft_model_path
    draft = load_draft_checkpoint(draft_path, dtype=torch_dtype, attn_implementation="sdpa")
    teacher = load_cosmos_teacher(main_model_path, dtype=torch_dtype, attn_implementation="sdpa", device="cpu")
    vision = None
    if getattr(config, "verl_nano_multimodal", False):
        from .media import NanoVision

        vision = NanoVision.load(draft.config.cosmos3_source, dtype=torch.bfloat16, device="cpu")
    settings = KLSettings.from_model_config(config)
    return NanoReplayStudent(
        draft,
        teacher,
        settings=settings,
        prefill_clean_kv_cache=prefill_clean_kv_cache,
        packed_draft_forward=packed_draft_forward,
        blocks_per_prompt=config.verl_nano_blocks_per_prompt,
        block_seed=config.verl_nano_block_seed,
        vision=vision,
    )
