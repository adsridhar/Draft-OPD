"""Lossless, token-only records for synchronous B16 Nano rollouts."""

import hashlib
import json
import random
from dataclasses import asdict, dataclass

BLOCK_SIZE = 16
PROPOSAL_COUNT = BLOCK_SIZE - 1


@dataclass(frozen=True)
class ProposalBlock:
    request_id: str
    prompt_hash: str
    # Offset of the known anchor in prompt + committed response.
    anchor_offset: int
    anchor: int
    proposals: tuple[int, ...]
    accepted_count: int
    correction: int
    # Number committed from proposals[:accepted_count] + correction after trimming.
    committed_count: int
    eos: bool
    capped: bool
    policy_version: int

    def __post_init__(self):
        if any(
            type(value) is not int
            for value in (self.anchor_offset, self.accepted_count, self.committed_count, self.policy_version)
        ):
            raise ValueError("trace counts, offsets and policy versions must be integers")
        if not self.request_id or not self.prompt_hash:
            raise ValueError("request_id and prompt_hash are required")
        if self.anchor_offset < 0 or self.policy_version < 0:
            raise ValueError("anchor_offset and policy_version must be nonnegative")
        if len(self.proposals) != PROPOSAL_COUNT:
            raise ValueError("B16 requires all 15 proposals, including the rejected suffix")
        if any(type(token) is not int or token < 0 for token in (self.anchor, *self.proposals, self.correction)):
            raise ValueError("token IDs must be nonnegative integers")
        if not 0 <= self.accepted_count <= PROPOSAL_COUNT:
            raise ValueError("accepted_count excludes both anchor and correction/bonus")
        if not 0 <= self.committed_count <= self.accepted_count + 1:
            raise ValueError("invalid trimmed committed_count")
        if not (self.eos or self.capped) and self.committed_count != self.accepted_count + 1:
            raise ValueError("only EOS/cap may trim a verified block")
        if self.accepted_count < PROPOSAL_COUNT and self.correction == self.proposals[self.accepted_count]:
            raise ValueError("a greedy rejection must differ from the target correction")

    @property
    def committed_tokens(self) -> tuple[int, ...]:
        return (self.proposals[: self.accepted_count] + (self.correction,))[: self.committed_count]

    def replay(self, sequence: tuple[int, ...], *, policy_version: int):
        """Return Nano input and each teacher prefix, without correcting a branch."""
        if policy_version != self.policy_version:
            raise ValueError("stale Nano proposal block")
        if self.anchor_offset >= len(sequence) or sequence[self.anchor_offset] != self.anchor:
            raise ValueError("trace anchor does not match the committed sequence")
        prefix = sequence[: self.anchor_offset + 1]
        teacher_prefixes = tuple(prefix + self.proposals[:i] for i in range(PROPOSAL_COUNT))
        return prefix, teacher_prefixes

    def to_dict(self):
        return asdict(self)

    @classmethod
    def from_dict(cls, value):
        return cls(**(value | {"proposals": tuple(value["proposals"])}))


def generation_budget(prompt_length: int, requested: int, *, context_length: int = 16384) -> int:
    if not 0 < prompt_length <= min(9216, context_length):
        raise ValueError("prompt exceeds the pilot prompt/context budget")
    if requested <= 0:
        raise ValueError("generation cap must be positive")
    return min(requested, context_length - prompt_length)


def select_blocks(blocks, *, limit, seed):
    """Deterministic per-prompt/version subsampling, shared by loss and counts."""
    if limit <= 0:
        raise ValueError("block selection limit must be positive")
    if len(blocks) <= limit:
        return blocks
    first = blocks[0]
    identity = (
        (first["prompt_hash"], first["policy_version"])
        if isinstance(first, dict)
        else (first.prompt_hash, first.policy_version)
    )
    digest = hashlib.sha256(repr((seed, identity)).encode()).digest()
    indices = sorted(random.Random(int.from_bytes(digest, "big")).sample(range(len(blocks)), limit))
    return [blocks[index] for index in indices]


def validate_trace(blocks, prompt: tuple[int, ...], *, request_id: str, prompt_hash: str, policy_version: int):
    """Reconstruct the committed response and reject mixed/stale/truncated traces."""
    if not prompt:
        raise ValueError("prompt must be nonempty")
    sequence = prompt
    stopped = False
    for block in blocks:
        if stopped:
            raise ValueError("blocks after EOS/cap")
        if block.request_id != request_id or block.prompt_hash != prompt_hash:
            raise ValueError("trace request/prompt identity mismatch")
        if block.anchor_offset != len(sequence) - 1:
            raise ValueError("trace contains a gap, overlap, or duplicated anchor")
        block.replay(sequence, policy_version=policy_version)
        sequence += block.committed_tokens
        stopped = block.eos or block.capped
    return sequence[len(prompt) :]


@dataclass
class RolloutTotals:
    verification_count: int = 0
    accepted_draft_tokens: int = 0
    committed_tokens: int = 0
    completion_tokens: int = 0
    elapsed_seconds: float = 0.0

    def add_wave(self, blocks, *, completion_tokens=0, elapsed_seconds=0.0):
        if completion_tokens < 0 or elapsed_seconds < 0:
            raise ValueError("completion counts and elapsed time must be nonnegative")
        for value in blocks:
            block = ProposalBlock.from_dict(value) if isinstance(value, dict) else value
            self.verification_count += 1
            self.accepted_draft_tokens += min(block.accepted_count, block.committed_count)
            self.committed_tokens += block.committed_count
        self.completion_tokens += completion_tokens
        self.elapsed_seconds += elapsed_seconds

    def metrics(self, *, include_timing=True):
        count = self.verification_count
        result = {
            "nano/verification_count": count,
            "nano/accepted_draft_tokens": self.accepted_draft_tokens,
            "nano/committed_tokens": self.committed_tokens,
            "nano/actual_rollout_al": self.accepted_draft_tokens / count if count else 0,
            "nano/committed_tokens_per_verification": self.committed_tokens / count if count else 0,
        }
        if include_timing:
            result.update(
                {
                    "nano/completion_tokens": self.completion_tokens,
                    "nano/rollout_seconds": self.elapsed_seconds,
                    "nano/rollout_tokens_per_second": self.completion_tokens / self.elapsed_seconds
                    if self.elapsed_seconds
                    else 0,
                }
            )
        return result


def rollout_metrics(blocks):
    totals = RolloutTotals()
    totals.add_wave(blocks)
    return totals.metrics(include_timing=False)


def validate_sequence_trace(sequence, blocks, *, prompt_length, policy_version):
    """Validate complete response metadata before entering distributed forwards."""
    sequence = tuple(sequence)
    if not 0 < prompt_length <= len(sequence):
        raise ValueError("invalid prompt length in Nano rollout")
    records = [ProposalBlock.from_dict(value) if isinstance(value, dict) else value for value in blocks]
    if not records:
        if len(sequence) > prompt_length + 1:
            raise ValueError("missing Nano blocks for a multi-token rollout response")
        return
    digest = hashlib.sha256(json.dumps(sequence[:prompt_length]).encode()).hexdigest()
    reconstructed = validate_trace(
        records,
        sequence[: prompt_length + 1],
        request_id=records[0].request_id,
        prompt_hash=digest,
        policy_version=policy_version,
    )
    if reconstructed != sequence[prompt_length + 1 :]:
        raise ValueError("Nano trace does not reconstruct the rollout response")
