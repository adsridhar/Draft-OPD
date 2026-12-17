"""Request-local native D3D caches containing only committed causal tokens."""

from dataclasses import dataclass
from types import SimpleNamespace

import torch

from .media import prepare_nano_media


@dataclass
class PrefixState:
    prefix: tuple
    cache: object
    rope_delta: torch.Tensor


class NativePrefixCache:
    def __init__(self, nano, *, prefill, denoise, vision=None):
        self.nano, self.prefill, self.denoise, self.vision = nano, prefill, denoise, vision
        self.states = {}
        self.prefill_tokens = self.append_tokens = 0

    def clear(self):
        self.states.clear()

    def retain(self, request_ids):
        self.states = {key: value for key, value in self.states.items() if key in request_ids}

    @torch.inference_mode()
    def propose(self, prefix, *, request_id=None, media=None):
        prefix = tuple(prefix)
        device = next(self.nano.parameters()).device
        anchor = len(prefix) - 1
        positions = torch.arange(anchor, anchor + 16, device=device)[None]
        state = self.states.get(request_id) if request_id is not None else None
        if state is not None and prefix[: len(state.prefix)] != state.prefix:
            raise ValueError("Nano request prefix rewound or changed without cache invalidation")
        if state is None:
            ids = torch.tensor([prefix], device=device)
            kwargs, adjusted = prepare_nano_media(self.vision, ids, positions, media)
            cache = self.prefill(
                self.nano,
                ids,
                torch.tensor([len(prefix)], device=device),
                **({"clean_model_kwargs": kwargs} if kwargs else {}),
            )
            state = PrefixState(prefix, cache, adjusted - positions)
            self.prefill_tokens += len(prefix)
        elif len(prefix) > len(state.prefix):
            # Native D3D inference fuses pending causal commits and the masked
            # block in one store_kv forward, then crops speculative KV away.
            start = len(state.prefix)
            pending = len(prefix) - start
            draft = [prefix[-1]] + [self.nano.config.mask_token_id] * 15
            ids = torch.tensor([prefix[start:] + tuple(draft)], device=device)
            mask = torch.zeros(pending + 16, start + pending + 16, dtype=torch.bool, device=device)
            mask[:, :start] = True
            mask[:pending, start : start + pending] = torch.ones(pending, pending, device=device).tril().bool()
            mask[pending:, start : start + pending - 1] = True
            mask[pending:, start + pending :] = True
            pos = torch.cat((torch.arange(start, len(prefix), device=device), positions[0]))[None]
            pos = pos + state.rope_delta[..., :1]
            try:
                output = self.nano(
                    ids,
                    position_ids=pos,
                    attention_mask=mask[None, None],
                    past_key_values=state.cache,
                    use_cache=True,
                    store_kv=True,
                    logits_to_keep=torch.arange(pending + 1, pending + 16, device=device),
                )
            except BaseException:
                state.cache.crop(start)
                raise
            state.cache.crop(len(prefix))
            self.append_tokens += pending
            state.prefix = prefix
            return [prefix[-1]] + output.logits[0].argmax(-1).tolist()
        if request_id is not None:
            self.states[request_id] = state
        draft = torch.full((1, 16), self.nano.config.mask_token_id, device=device, dtype=torch.long)
        draft[0, 0] = prefix[-1]
        keys = torch.arange(len(prefix) + 16, device=device)
        mask = ((keys < anchor) | (keys >= len(prefix)))[None, None, None].expand(1, 1, 16, -1)
        batch = SimpleNamespace(
            draft_input_ids=draft,
            anchor_positions=torch.tensor([[anchor]], device=device),
            attention_mask=mask,
            position_ids=positions + state.rope_delta,
            logit_keep_indices=torch.arange(1, 16, device=device),
        )
        output = self.denoise(self.nano, batch, clean_cache=state.cache, gradient_checkpointing=False)
        return [prefix[-1]] + output.logits[0].argmax(-1).tolist()
