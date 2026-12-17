"""CPU coverage of NanoWorker with the real verifier and mocked GPU plumbing.

Model execution, GPU allocation kernels and scheduler transport are doubles.
Greedy verification, KV accounting, metadata and NanoWorker itself are real code.
"""

import importlib.util
import sys
from collections import Counter
from enum import IntEnum
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
from d3d_opd.trace import ProposalBlock, rollout_metrics, validate_sequence_trace

_SRT = Path(__file__).resolve().parents[4] / "sglang-dflash/python/sglang/srt"


class Mode(IntEnum):
    DECODE = 0
    EXTEND = 1
    TARGET_VERIFY = 2
    IDLE = 3

    def is_idle(self):
        return self == self.IDLE

    def is_extend(self):
        return self == self.EXTEND


@pytest.fixture
def nano_runtime(monkeypatch):
    def stub(name, **values):
        module = ModuleType(name)
        module.__dict__.update(values)
        monkeypatch.setitem(sys.modules, name, module)
        return module

    def load(name, relative):
        spec = importlib.util.spec_from_file_location(name, _SRT / relative)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, name, module)
        spec.loader.exec_module(module)
        return module

    for package in (
        "sglang",
        "sglang.srt",
        "sglang.srt.speculative",
        "sglang.srt.managers",
        "sglang.srt.layers",
        "sglang.srt.layers.quantization",
        "sglang.srt.layers.attention",
        "sglang.srt.mem_cache",
        "sglang.srt.model_executor",
    ):
        stub(package, __path__=[])
    stub("sglang.srt.environ", envs=SimpleNamespace())
    stub("sglang.srt.constants", GPU_MEMORY_TYPE_WEIGHTS="weights")
    stub("sglang.srt.utils", is_cuda=lambda: False)
    stub("sglang.srt.layers.quantization.unquant", UnquantizedLinearMethod=type("UnquantizedLinearMethod", (), {}))
    stub("sglang.srt.layers.sampler", apply_custom_logit_processor=None)
    stub("sglang.srt.layers.attention.utils", create_flashinfer_kv_indices_triton=None)
    stub("sglang.srt.layers.logits_processor", LogitsProcessorOutput=SimpleNamespace)
    stub(
        "sglang.srt.managers.schedule_batch",
        ScheduleBatch=object,
        FINISH_LENGTH=type("Length", (), {}),
        FINISH_MATCHED_TOKEN=type("EOS", (), {}),
    )
    stub(
        "sglang.srt.managers.scheduler",
        GenerationBatchResult=SimpleNamespace,
        is_health_check_generate_req=lambda req: req.rid.startswith("HEALTH_CHECK"),
    )
    stub(
        "sglang.srt.model_executor.forward_batch_info",
        CaptureHiddenMode=SimpleNamespace(NULL=0, FULL=1),
        ForwardMode=Mode,
    )
    stub(
        "sglang.srt.mem_cache.common",
        alloc_token_slots=lambda cache, count: cache.allocate(count),
        alloc_paged_token_slots_extend=None,
        get_last_loc=None,
    )

    def assign(req_indices, table, starts, ends, locations, batch_size):
        cursor = 0
        for i in range(batch_size):
            count = int(ends[i] - starts[i])
            table[req_indices[i], starts[i] : ends[i]] = locations[cursor : cursor + count]
            cursor += count
        assert cursor == len(locations)

    stub("sglang.srt.speculative.spec_utils", assign_req_to_token_pool_func=assign)
    stub("sglang.srt.speculative.dflash_worker", DFlashWorker=object)
    load("sglang.srt.speculative.spec_info", "speculative/spec_info.py")
    load("sglang.srt.managers.customized_info_utils", "managers/customized_info_utils.py")
    load("sglang.srt.speculative.dflash_utils", "speculative/dflash_utils.py")
    load("sglang.srt.speculative.dflash_info", "speculative/dflash_info.py")
    weights = load("sglang.srt.speculative.nano_weights", "speculative/nano_weights.py")
    worker = load("sglang.srt.speculative.nano_worker", "speculative/nano_worker.py")
    return SimpleNamespace(worker=worker, weights=weights)


def make_batch(runtime, *, cap=100, eos=None):
    req = SimpleNamespace(
        origin_input_ids=[1, 2],
        output_ids=[3],
        rid="r",
        multimodal_inputs=None,
        grammar=None,
        customized_info=None,
        finished_reason=None,
        kv_committed_len=2,
        kv_allocated_len=2,
        spec_verify_ct=0,
        spec_accepted_tokens=0,
        spec_acceptance_histogram=Counter(),
        sampling_params=SimpleNamespace(
            custom_params={"nano_policy_version": 0},
            frequency_penalty=0,
            presence_penalty=0,
            repetition_penalty=1,
            stop_strs=[],
            stop_regex_strs=[],
            logit_bias=None,
            min_new_tokens=0,
            max_new_tokens=cap,
        ),
    )

    def check_finished():
        if len(req.output_ids) >= req.sampling_params.max_new_tokens:
            req.finished_reason = runtime.worker.FINISH_LENGTH()
        elif req.output_ids[-1] == eos:
            req.finished_reason = runtime.worker.FINISH_MATCHED_TOKEN()

    req.check_finished = check_finished
    req.finished = lambda: req.finished_reason is not None
    req.update_spec_acceptance_histogram = lambda count: req.spec_acceptance_histogram.update([count])
    freed = []
    batch = SimpleNamespace(
        reqs=[req],
        return_logprob=False,
        has_grammar=False,
        sampling_info=None,
        forward_mode=Mode.DECODE,
        is_extend_in_batch=False,
        device="cpu",
        req_pool_indices=torch.tensor([0]),
        seq_lens=torch.tensor([2]),
        seq_lens_cpu=torch.tensor([2]),
        seq_lens_sum=2,
        req_to_token_pool=SimpleNamespace(req_to_token=torch.full((1, 128), -1)),
        tree_cache=SimpleNamespace(allocate=lambda count: torch.arange(20, 20 + count)),
        token_to_kv_pool_allocator=SimpleNamespace(free=lambda ids: freed.extend(ids.tolist())),
    )
    batch.batch_size = lambda: len(batch.reqs)
    batch.get_model_worker_batch = lambda: batch
    return batch, freed


def make_worker(runtime, accepted):
    worker = runtime.worker.NanoWorker.__new__(runtime.worker.NanoWorker)
    worker.device, worker.page_size = "cpu", 1
    worker.model_runner = SimpleNamespace(attn_backend=object())
    worker.weights = runtime.weights.NanoWeightUpdate(torch.nn.Linear(1, 1))
    worker._propose = lambda prefix, media=None, **kwargs: [prefix[-1]] + list(range(4, 19))
    worker.prefix_cache = SimpleNamespace(states={}, retain=lambda ids: None, clear=lambda: None)
    calls = []

    def target(batch, **kwargs):
        calls.append(kwargs)
        predictions = list(range(4, 19)) + [30]
        predictions[accepted] = 30
        logits = torch.full((16, 32), -10.0)
        logits[torch.arange(16), torch.tensor(predictions)] = 10.0
        return SimpleNamespace(logits_output=SimpleNamespace(next_token_logits=logits, hidden_states=None))

    worker.target_worker = SimpleNamespace(forward_batch_generation=target)
    return worker, calls


@pytest.mark.parametrize(
    "accepted,cap,eos,committed,actual_accepted",
    [
        (0, 100, None, 1, 0),
        (3, 100, None, 4, 3),
        (15, 100, None, 16, 15),
        (15, 2, None, 1, 1),
        (15, 100, 4, 1, 1),
    ],
)
def test_real_verifier_metadata_and_kv_accounting(nano_runtime, accepted, cap, eos, committed, actual_accepted):
    batch, freed = make_batch(nano_runtime, cap=cap, eos=eos)
    worker, calls = make_worker(nano_runtime, accepted)
    result = worker.forward_batch_generation(batch)
    req = batch.reqs[0]
    records = [value for chunk in req.customized_info["nano_blocks"] for value in chunk]
    assert len(records) == 1
    record = ProposalBlock.from_dict(records[0])
    assert record.accepted_count == accepted and record.committed_count == committed
    assert len(record.proposals) == 15
    validate_sequence_trace(req.origin_input_ids + req.output_ids, records, prompt_length=2, policy_version=0)
    assert rollout_metrics(records)["nano/accepted_draft_tokens"] == actual_accepted
    assert req.spec_accepted_tokens == result.num_accepted_tokens == actual_accepted
    assert req.spec_acceptance_histogram == {actual_accepted: 1}
    assert batch.seq_lens.tolist() == [2 + committed]
    assert req.kv_committed_len == req.kv_allocated_len == 2 + committed
    assert len(freed) == 16 - committed
    assert not set(batch.out_cache_loc.tolist()) & set(freed)
    assert calls == [{"is_verify": True}]
    assert result.logits_output.hidden_states is None


@pytest.mark.parametrize("limit", [1, 128])
def test_round_limit_stops_after_complete_verified_block(nano_runtime, limit):
    batch, _ = make_batch(nano_runtime, cap=4096)
    req = batch.reqs[0]
    req.nano_rounds = limit - 1
    req.sampling_params.custom_params["nano_max_rounds"] = limit
    worker, _ = make_worker(nano_runtime, accepted=3)
    worker.forward_batch_generation(batch)
    records = [value for chunk in req.customized_info["nano_blocks"] for value in chunk]
    assert req.nano_rounds == limit and req.finished()
    assert records[-1]["capped"] and records[-1]["committed_count"] == 4
    assert len(req.output_ids) == 5
    validate_sequence_trace(req.origin_input_ids + req.output_ids, records, prompt_length=2, policy_version=0)


def test_stale_and_partial_policy_fail_before_target_execution(nano_runtime):
    batch, _ = make_batch(nano_runtime)
    worker, calls = make_worker(nano_runtime, 0)
    batch.reqs[0].sampling_params.custom_params["nano_policy_version"] = 1
    with pytest.raises(ValueError, match="stale"):
        worker.forward_batch_generation(batch)
    worker.weights.pending_names.add("weight")
    with pytest.raises(RuntimeError, match="incomplete"):
        worker.forward_batch_generation(batch)
    assert not calls


def test_custom_logit_processing_is_rejected_before_target_execution(nano_runtime):
    batch, _ = make_batch(nano_runtime)
    worker, calls = make_worker(nano_runtime, 0)
    batch.sampling_info = SimpleNamespace(is_all_greedy=True, has_custom_logit_processor=True)
    with pytest.raises(ValueError, match="greedy"):
        worker.forward_batch_generation(batch)
    assert not calls


def test_upstream_health_probe_only_executes_target_prefill(nano_runtime):
    batch, _ = make_batch(nano_runtime)
    worker, calls = make_worker(nano_runtime, 0)
    batch.forward_mode = Mode.EXTEND
    batch.get_model_worker_batch = lambda: batch
    req = batch.reqs[0]
    req.rid = "HEALTH_CHECK_test"
    req.origin_input_ids = [0]
    req.sampling_params.max_new_tokens = 1
    req.sampling_params.custom_params = {}
    worker.weights.pending_names.add("weight")
    worker.forward_batch_generation(batch)
    assert calls == [{}]
    assert req.customized_info is None
