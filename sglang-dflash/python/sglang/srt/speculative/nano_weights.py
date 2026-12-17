"""Full-tensor Nano update transaction, independent of target weights and KV."""

import torch


class NanoWeightUpdate:
    def __init__(self, nano):
        self.nano = nano
        self.version = 0
        self.initialized = False
        self.pending_names = set()

    @torch.no_grad()
    def apply(self, tensors, *, version=None):
        params = dict(self.nano.named_parameters())
        tensors = list(tensors)
        names = [name for name, _ in tensors]
        if len(set(names)) != len(names) or set(names) & self.pending_names:
            raise ValueError("duplicate Nano update tensor")
        for name, tensor in tensors:
            if name not in params or params[name].shape != tensor.shape:
                raise ValueError(f"invalid Nano update tensor: {name}")
        if version is not None:
            version = int(version)
            if self.pending_names | set(names) != set(params):
                raise ValueError("incomplete Nano policy commit")
            if version < 0 or (self.initialized and version <= self.version):
                raise ValueError("stale Nano policy commit")
        # A failed device copy must also prevent serving a partially copied model.
        self.pending_names.update(names)
        for name, tensor in tensors:
            params[name].copy_(tensor)
        if version is not None:
            parameter = next(self.nano.parameters())
            if parameter.is_cuda:
                torch.cuda.synchronize(parameter.device)
            self.version = version
            self.initialized = True
            self.pending_names.clear()
