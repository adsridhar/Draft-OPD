from datetime import timedelta

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from d3d_opd.loss import KLSettings, exact_kl_sums, global_denominators, normalized_kl, stream_weights
from torch.nn.parallel import DistributedDataParallel


def distributed_worker(rank, rendezvous, mode, tail):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo", init_method=f"file://{rendezvous}", rank=rank, world_size=2, timeout=timedelta(seconds=30)
    )
    try:
        torch.manual_seed(51)
        reference = torch.nn.Linear(3, 5, bias=False)
        model = DistributedDataParallel(torch.nn.Linear(3, 5, bias=False))
        model.module.load_state_dict(reference.state_dict())
        inputs = torch.randn(2, 15, 3)
        teacher = torch.randn(2, 15, 5, requires_grad=True)
        settings = KLSettings(0.7, 1.3, 0.9, mode=mode, post_rejection_weight=tail)
        accepted, rejected = stream_weights(torch.tensor([15, 0]), settings=settings)
        expected_sums, expected_counts = exact_kl_sums(
            reference(inputs), teacher, accepted, rejected, settings=settings
        )
        normalized_kl(expected_sums, expected_counts, settings=settings, world_size=1).backward()
        local_sums, local_counts = exact_kl_sums(
            model(inputs[rank : rank + 1]),
            teacher[rank : rank + 1],
            accepted[rank : rank + 1],
            rejected[rank : rank + 1],
            settings=settings,
        )
        # Rank zero has an empty rejected stream; rank one an empty accepted stream.
        counts = global_denominators(local_counts)
        loss = normalized_kl(local_sums, counts, settings=settings, world_size=2)
        loss.backward()
        torch.testing.assert_close(model.module.weight.grad, reference.weight.grad)
        assert teacher.grad is None
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("mode,tail", [("accepted_rejected", 1.0), ("hard_ce_rkl", 1.0), ("hard_ce_rkl", 0.1)])
def test_two_rank_empty_stream_collectives_and_gradients(tmp_path, mode, tail):
    mp.spawn(distributed_worker, args=(str(tmp_path / "rendezvous"), mode, tail), nprocs=2, join=True)
