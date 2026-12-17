"""Synchronous greedy B16 Nano worker, with an independent native denoiser.

The initial pilot keeps complete models on each GPU. Target verification and KV
accounting reuse DFlashVerifyInput; no target hidden states enter Nano's cache.
D3D's ``training`` package must be configured explicitly in the worker environment.
"""

import hashlib
import json

import torch
from sglang.srt.constants import GPU_MEMORY_TYPE_WEIGHTS
from sglang.srt.managers.schedule_batch import FINISH_LENGTH, FINISH_MATCHED_TOKEN
from sglang.srt.managers.scheduler import (
    GenerationBatchResult,
    is_health_check_generate_req,
)
from sglang.srt.model_executor.forward_batch_info import CaptureHiddenMode, ForwardMode
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_utils import (
    compute_dflash_accept_len_and_bonus,
    resolve_dflash_verify_mask_policy,
)
from sglang.srt.speculative.dflash_worker import DFlashWorker
from sglang.srt.speculative.nano_weights import NanoWeightUpdate


class NanoVerifyInput(DFlashVerifyInput):
    @staticmethod
    def _accepted_draft_count(accepted: int, committed: int) -> int:
        # EOS/cap can stop on an accepted proposal before any correction/bonus.
        return min(accepted, committed)


class NanoWorker(DFlashWorker):
    def __init__(
        self,
        server_args,
        gpu_id,
        tp_rank,
        dp_rank,
        moe_ep_rank,
        attn_cp_rank,
        moe_dp_rank,
        nccl_port,
        target_worker,
    ):
        # Deliberately do not initialize DFlash's target-feature draft model.
        from training.train.model_utils import (
            load_draft_checkpoint,
            packed_draft_forward,
            prefill_clean_kv_cache,
        )

        if server_args.tp_size != 1 or not server_args.disable_overlap_schedule:
            raise ValueError(
                "Nano pilot requires TP1 and synchronous non-overlap scheduling"
            )
        self.target_worker = target_worker
        self.model_runner = target_worker.model_runner
        self.device = target_worker.device
        self.page_size = server_args.page_size
        self.block_size = self.speculative_num_draft_tokens = 16
        config_path = server_args.speculative_draft_model_path
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(config_path, trust_remote_code=True)
        if (
            not getattr(config, "d3d_draft", False)
            or config.model_type != "qwen3"
            or getattr(config, "selector_rank", 0)
            or getattr(config, "selector_type", "codebook") != "codebook"
            or getattr(config, "prediction_injection_layers", None)
            or getattr(config, "quantization_config", None)
        ):
            raise ValueError(
                "NANO requires plain converted Nano weights; selector/injection/quantization are unsupported"
            )
        with self.model_runner.memory_saver_adapter.region(
            GPU_MEMORY_TYPE_WEIGHTS, enable_cpu_backup=True
        ):
            self.nano = load_draft_checkpoint(
                config_path, dtype=torch.bfloat16, attn_implementation="sdpa"
            )
            self.nano.to(self.device).eval().requires_grad_(False)
            self.vision = None
            if getattr(config, "cosmos3_source", None):
                from verl.experimental.d3d_opd.media import NanoVision

                self.vision = NanoVision.load(
                    config.cosmos3_source, dtype=torch.bfloat16, device=self.device
                )
        self.prefill = prefill_clean_kv_cache
        self.denoise = packed_draft_forward
        self.weights = NanoWeightUpdate(self.nano)
        from verl.experimental.d3d_opd.serving_cache import NativePrefixCache

        self.prefix_cache = NativePrefixCache(
            self.nano, prefill=self.prefill, denoise=self.denoise, vision=self.vision
        )

    @property
    def policy_version(self):
        return self.weights.version

    def _propose(self, prefix, media=None, *, request_id=None):
        return self.prefix_cache.propose(prefix, request_id=request_id, media=media)

    def forward_batch_generation(self, batch, **kwargs):
        # Upstream readiness probes generate one target-only bootstrap token and
        # carry no training policy version. They never execute Nano.
        if batch.forward_mode.is_extend() and all(
            is_health_check_generate_req(req)
            and req.origin_input_ids == [0]
            and req.sampling_params.max_new_tokens == 1
            for req in batch.reqs
        ):
            return self.target_worker.forward_batch_generation(
                batch.get_model_worker_batch(), **kwargs
            )
        if self.weights.pending_names:
            raise RuntimeError(
                "Nano weight update is incomplete; generation is disabled"
            )
        if (
            batch.return_logprob
            or batch.has_grammar
            or (
                batch.sampling_info is not None
                and (
                    not batch.sampling_info.is_all_greedy
                    or batch.sampling_info.has_custom_logit_processor
                )
            )
        ):
            raise ValueError(
                "Nano pilot supports only greedy, unconstrained text generation"
            )
        for req in batch.reqs:
            custom = req.sampling_params.custom_params or {}
            if custom.get("nano_policy_version") != self.policy_version:
                raise ValueError("missing/stale Nano request policy version")
            limit = custom.get("nano_max_rounds", 128)
            if type(limit) is not int or limit <= 0:
                raise ValueError("nano_max_rounds must be a positive integer")
            params = req.sampling_params
            if (
                params.frequency_penalty != 0
                or params.presence_penalty != 0
                or params.repetition_penalty != 1
                or params.stop_strs
                or params.stop_regex_strs
                or params.logit_bias
                or params.min_new_tokens != 0
            ):
                raise ValueError(
                    "Nano pilot requires unmodified greedy distributions and token EOS/length stops"
                )
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            return self.target_worker.forward_batch_generation(
                batch.get_model_worker_batch(), **kwargs
            )
        if batch.forward_mode.is_idle():
            return self.target_worker.forward_batch_generation(
                batch.get_model_worker_batch(), **kwargs
            )
        self.prefix_cache.retain({req.rid for req in batch.reqs})
        prefixes, media = [], []
        for req in batch.reqs:
            state = self.prefix_cache.states.get(req.rid)
            if state is not None:
                prefix = state.prefix[: len(req.origin_input_ids)] + tuple(
                    req.output_ids
                )
                inputs = None
            elif req.multimodal_inputs is None:
                prefix, inputs = (
                    tuple(req.origin_input_ids) + tuple(req.output_ids),
                    None,
                )
            else:
                from verl.experimental.d3d_opd.media import serving_media

                prefix, inputs = serving_media(req, self.vision.config)
            prefixes.append(prefix)
            media.append(inputs)
        candidates = torch.tensor(
            [
                self._propose(prefix, inputs, request_id=req.rid)
                for req, prefix, inputs in zip(batch.reqs, prefixes, media, strict=True)
            ],
            device=self.device,
        )
        positions = (
            batch.seq_lens[:, None] + torch.arange(16, device=self.device)[None, :]
        )
        verify = NanoVerifyInput(
            draft_token=candidates.flatten(),
            positions=positions.flatten(),
            draft_token_num=16,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            requires_target_hidden=False,
        )
        _, custom_mask = resolve_dflash_verify_mask_policy(
            self.model_runner.attn_backend
        )
        verify.prepare_for_verify(batch, self.page_size, build_custom_mask=custom_mask)
        batch.forward_mode = ForwardMode.TARGET_VERIFY
        batch.spec_info = verify
        before = [len(req.output_ids) for req in batch.reqs]
        output = self.target_worker.forward_batch_generation(
            batch.get_model_worker_batch(), is_verify=True, **kwargs
        )
        accepted, bonus = compute_dflash_accept_len_and_bonus(
            candidates=candidates,
            target_predict=output.logits_output.next_token_logits.argmax(-1).view(
                -1, 16
            ),
        )
        for i, req in enumerate(batch.reqs):
            limit = (req.sampling_params.custom_params or {}).get(
                "nano_max_rounds", 128
            )
            req.nano_rounds = getattr(req, "nano_rounds", 0) + 1
            if req.nano_rounds >= limit:
                # Let the existing verifier finish at the end of this complete
                # verified block, preserving its EOS and KV-release handling.
                req.sampling_params.max_new_tokens = min(
                    req.sampling_params.max_new_tokens,
                    len(req.output_ids) + int(accepted[i]) + 1,
                )
        next_ids, _committed, _, trimmed_accepts = verify.verify(
            batch=batch, logits_output=output.logits_output, page_size=self.page_size
        )
        for i, req in enumerate(batch.reqs):
            custom = req.sampling_params.custom_params or {}
            prompt_hash = custom.get("nano_prompt_hash")
            if not prompt_hash:
                prompt_hash = hashlib.sha256(
                    json.dumps(req.origin_input_ids).encode()
                ).hexdigest()
            count = len(req.output_ids) - before[i]
            record = {
                "request_id": req.rid,
                "prompt_hash": prompt_hash,
                "anchor_offset": len(prefixes[i]) - 1,
                "anchor": prefixes[i][-1],
                "proposals": candidates[i, 1:].tolist(),
                "accepted_count": int(accepted[i]),
                "correction": int(bonus[i]),
                "committed_count": count,
                "eos": isinstance(req.finished_reason, FINISH_MATCHED_TOKEN),
                "capped": isinstance(req.finished_reason, FINISH_LENGTH),
                "policy_version": self.policy_version,
            }
            if req.finished_reason is not None and not (
                record["eos"] or record["capped"]
            ):
                raise ValueError("Nano pilot supports token EOS and length caps only")
            if req.customized_info is None:
                req.customized_info = {}
            chunks = req.customized_info.setdefault("nano_blocks", [])
            chunks.extend([[] for _ in range(len(req.output_ids) - len(chunks))])
            if count:
                chunks[-1] = [record]
        self.prefix_cache.retain({req.rid for req in batch.reqs if not req.finished()})
        batch.spec_info = None
        batch.forward_mode = ForwardMode.DECODE
        return GenerationBatchResult(
            logits_output=output.logits_output,
            next_token_ids=next_ids,
            num_accepted_tokens=sum(trimmed_accepts),
            accept_length_per_req_cpu=trimmed_accepts,
            can_run_cuda_graph=False,
        )

    @torch.no_grad()
    def update_weights_from_tensor(self, recv_req):
        from sglang.srt.model_executor.model_runner import _unwrap_tensor
        from sglang.srt.utils import MultiprocessingSerializer
        from sglang.srt.utils.patch_torch import monkey_patch_torch_reductions

        if not recv_req.draft_model_only or recv_req.load_format not in (
            None,
            "direct",
        ):
            return False, "Nano requires draft-only full tensor updates"
        monkey_patch_torch_reductions()
        tensors = MultiprocessingSerializer.deserialize(
            recv_req.serialized_named_tensors[0]
        )
        self.clear_cache_pool()
        self.weights.apply(
            (
                (name, _unwrap_tensor(value, tp_rank=0, device=self.device))
                for name, value in tensors
            ),
            version=recv_req.weight_version,
        )
        return True, "Nano tensors updated; Super unchanged"

    def clear_cache_pool(self):
        self.prefix_cache.clear()
