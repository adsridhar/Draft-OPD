"""Full-vocabulary Nano distillation objectives and distributed normalization."""

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F


@dataclass(frozen=True)
class KLSettings:
    accepted_weight: float
    rejected_weight: float
    rejected_decay: float
    mode: str = "accepted_rejected"
    hard_ce_weight: float = 0.8
    reverse_clip: float = 0.01
    post_rejection_weight: float = 1.0

    def __post_init__(self):
        if self.mode not in {"accepted_rejected", "hard_ce_rkl"}:
            raise ValueError("unsupported Nano loss mode")
        if not math.isfinite(self.hard_ce_weight) or not 0 <= self.hard_ce_weight <= 1:
            raise ValueError("hard_ce_weight must lie in [0, 1]")
        if not math.isfinite(self.reverse_clip) or self.reverse_clip <= 0:
            raise ValueError("reverse_clip must be positive")
        if not math.isfinite(self.post_rejection_weight) or not 0 <= self.post_rejection_weight <= 1:
            raise ValueError("post_rejection_weight must lie in [0, 1]")
        if any(not math.isfinite(x) or x < 0 for x in (self.accepted_weight, self.rejected_weight)):
            raise ValueError("KL mixture weights must be finite and nonnegative")
        if self.accepted_weight + self.rejected_weight == 0:
            raise ValueError("at least one KL stream must have positive weight")
        if not math.isfinite(self.rejected_decay) or not 0 < self.rejected_decay <= 1:
            raise ValueError("rejected_decay must lie in (0, 1]")

    @classmethod
    def from_model_config(cls, config):
        return cls(
            config.verl_nano_accepted_weight,
            config.verl_nano_rejected_weight,
            config.verl_nano_rejected_decay,
            mode=getattr(config, "verl_nano_loss_mode", "accepted_rejected"),
            hard_ce_weight=getattr(config, "verl_nano_hard_ce_weight", 0.8),
            reverse_clip=getattr(config, "verl_nano_reverse_clip", 0.01),
            post_rejection_weight=getattr(config, "verl_nano_post_rejection_weight", 1.0),
        )


def stream_weights(accepted_counts, *, settings: KLSettings, positions: int = 15):
    if accepted_counts.ndim != 1 or ((accepted_counts < 0) | (accepted_counts > positions)).any():
        raise ValueError("accepted counts must be a vector of valid proposal counts")
    offsets = torch.arange(positions, device=accepted_counts.device)[None, :]
    if settings.mode == "hard_ce_rkl":
        # Include the first failure: its teacher history is still an accepted prefix.
        weights = torch.where(offsets <= accepted_counts[:, None], 1.0, settings.post_rejection_weight)
        return weights, weights
    accepted = offsets < accepted_counts[:, None]
    # Decay uses absolute proposal offset: the first proposal has weight 1.
    rejected = (~accepted).float() * settings.rejected_decay**offsets
    return accepted.float(), rejected


def exact_kl_sums(nano_logits, super_logits, accepted_weights, rejected_weights, *, settings=None):
    """Return differentiable local numerators and detached stream denominators."""
    if nano_logits.shape != super_logits.shape or nano_logits.ndim < 2:
        raise ValueError("Nano and Super must supply the same full vocabulary")
    if accepted_weights.shape != nano_logits.shape[:-1] or rejected_weights.shape != accepted_weights.shape:
        raise ValueError("KL masks must match proposal positions")
    if (accepted_weights < 0).any() or (rejected_weights < 0).any():
        raise ValueError("stream weights must be nonnegative")
    hard_ce = settings is not None and settings.mode == "hard_ce_rkl"
    if not hard_ce and (accepted_weights.bool() & rejected_weights.bool()).any():
        raise ValueError("accepted and rejected streams must be disjoint")
    log_q = F.log_softmax(nano_logits.float(), dim=-1)
    log_p = F.log_softmax(super_logits.detach().float(), dim=-1)
    if hard_ce:
        forward = -log_q.gather(-1, super_logits.detach().argmax(-1, keepdim=True)).squeeze(-1)
        # Clip each vocabulary contribution before summing, as in AdaFlash.
        reverse = (log_q.exp() * (log_q - log_p)).clamp(max=settings.reverse_clip).sum(dim=-1)
    else:
        forward = (log_p.exp() * (log_p - log_q)).sum(dim=-1)
        reverse = (log_q.exp() * (log_q - log_p)).sum(dim=-1)
    numerators = torch.stack(((forward * accepted_weights).sum(), (reverse * rejected_weights).sum()))
    denominators = torch.stack((accepted_weights.sum(), rejected_weights.sum())).detach().float()
    return numerators, denominators


def global_denominators(local_denominators, *, group=None):
    """Call once per whole optimizer batch on every rank, including empty ranks."""
    totals = local_denominators.detach().clone()
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(totals, group=group)
    return totals


def normalized_kl(numerators, denominators, *, settings: KLSettings, world_size: int):
    """Scale local sums for FSDP's gradient averaging across ranks.

    With accumulation, pass the same whole-update denominators for every microbatch
    and SUM the microbatch gradients; do not average microbatch means again.
    No conditional collectives occur in this function.
    """
    if world_size < 1:
        raise ValueError("world_size must be positive")
    if numerators.shape != (2,) or denominators.shape != (2,):
        raise ValueError("expected accepted/rejected stream pairs")
    weights = numerators.new_tensor((settings.accepted_weight, settings.rejected_weight))
    if settings.mode == "hard_ce_rkl":
        weights = numerators.new_tensor((settings.hard_ce_weight, 1 - settings.hard_ce_weight))
    safe_denominators = torch.where(denominators > 0, denominators, torch.ones_like(denominators))
    return (numerators / safe_denominators * (denominators > 0) * weights).sum() * world_size
