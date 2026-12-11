"""Execution-only memory controls; no change to attention or loss semantics."""

from contextlib import nullcontext
from functools import wraps

import torch
from torch.utils._pytree import tree_flatten, tree_unflatten, tree_map
from torch.utils.checkpoint import checkpoint


def checkpoint_on_cpu(function, *args, **kwargs):
    """Offload explicit checkpoint inputs, including kwargs and recurrent states.

    Unlike saved-tensor hooks alone, this also covers tensor kwargs retained by
    the checkpoint closure. Copies of differentiable inputs keep their autograd
    edges. Each invocation/recomputation restores only its own inputs. A tiny
    device anchor lets checkpoint preserve CUDA RNG/autocast despite CPU inputs.
    """
    flat, spec = tree_flatten((args, kwargs))
    devices = [v.device if isinstance(v, torch.Tensor) else None for v in flat]
    device = next((d for d in devices if d is not None and d.type == 'cuda'), torch.device('cpu'))
    packed = [v.to('cpu', copy=True) if isinstance(v, torch.Tensor) else v for v in flat]

    def restored_forward(anchor, *inputs):
        restored = [v.to(d) if d is not None else v for v, d in zip(inputs, devices)]
        positional, named = tree_unflatten(restored, spec)
        return function(*positional, **named)

    return checkpoint(restored_forward, torch.empty(0, device=device), *packed, use_reentrant=False)


def saved_tensor_offload(enabled):
    return torch.autograd.graph.save_on_cpu(pin_memory=False) if enabled else nullcontext()


def offload_training_activations(function):
    @wraps(function)
    def wrapped(self, *args, **kwargs):
        with saved_tensor_offload(getattr(self.config, 'activation_cpu_offload', False)):
            return function(self, *args, **kwargs)
    return wrapped


def detach_log_tensors(logs):
    return tree_map(lambda x: x.detach().cpu() if isinstance(x, torch.Tensor) else x, logs)


def offload_vae_call(function):
    """Temporarily move an idle VAE to the input device, then release its caches."""
    @wraps(function)
    def wrapped(self, tensor, *args, **kwargs):
        if not getattr(self, 'cpu_offload', False):
            return function(self, tensor, *args, **kwargs)
        if torch.is_grad_enabled() and (tensor.requires_grad or any(p.requires_grad for p in self.model.parameters())):
            raise RuntimeError('VAE CPU offload requires a frozen, no-gradient VAE call')
        self.model.to(tensor.device)
        try:
            return function(self, tensor, *args, **kwargs)
        finally:
            self.model.clear_cache()
            self.model.cpu()
    return wrapped
