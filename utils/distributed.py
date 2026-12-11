# Modified/integrated for Beyond-the-Window.

from datetime import timedelta
from functools import partial
import os
import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullStateDictConfig, FullyShardedDataParallel as FSDP, MixedPrecision, ShardingStrategy, StateDictType
from torch.distributed.fsdp.api import CPUOffload, BackwardPrefetch
from torch.distributed.fsdp.wrap import size_based_auto_wrap_policy, transformer_auto_wrap_policy

def fsdp_state_dict(model):
    fsdp_fullstate_save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, fsdp_fullstate_save_policy):
        checkpoint = model.state_dict()
    return checkpoint

def fsdp_wrap(module, sharding_strategy='full', mixed_precision=False, wrap_strategy='size', min_num_params=int(50000000.0), transformer_module=None, cpu_offload=False, backward_prefetch='pre'):
    if mixed_precision:
        mixed_precision_policy = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.float32, buffer_dtype=torch.float32, cast_forward_inputs=False)
    else:
        mixed_precision_policy = None
    if wrap_strategy == 'transformer':
        auto_wrap_policy = partial(transformer_auto_wrap_policy, transformer_layer_cls=transformer_module)
    elif wrap_strategy == 'size':
        auto_wrap_policy = partial(size_based_auto_wrap_policy, min_num_params=min_num_params)
    else:
        raise ValueError(f'Invalid wrap strategy: {wrap_strategy}')
    os.environ['NCCL_CROSS_NIC'] = '1'
    sharding_strategy = {'full': ShardingStrategy.FULL_SHARD, 'hybrid_full': ShardingStrategy.HYBRID_SHARD, 'hybrid_zero2': ShardingStrategy._HYBRID_SHARD_ZERO2, 'no_shard': ShardingStrategy.NO_SHARD}[sharding_strategy]
    prefetch = {None: None, 'none': None, 'pre': BackwardPrefetch.BACKWARD_PRE, 'post': BackwardPrefetch.BACKWARD_POST}[backward_prefetch]
    module = FSDP(module, auto_wrap_policy=auto_wrap_policy, sharding_strategy=sharding_strategy, mixed_precision=mixed_precision_policy, device_id=torch.cuda.current_device(), limit_all_gathers=True, use_orig_params=True, cpu_offload=CPUOffload(offload_params=cpu_offload), sync_module_states=False, backward_prefetch=prefetch, forward_prefetch=False)
    return module

def all_reduce_mean_grad(grad, world_size=None, group=None):
    """Synchronize an external module's gradient outside FSDP/DDP.

    Collective backends require dense contiguous tensors, while gradients of
    transposed/einsum fast-weight parameters may retain non-contiguous strides.
    Returning the contiguous reduced tensor is valid for an autograd hook and
    lets AccumulateGrad store it as the parameter gradient.
    """
    if grad.is_sparse:
        raise RuntimeError('External memory gradient synchronization requires dense gradients')
    reduced = grad.contiguous()
    dist.all_reduce(reduced, op=dist.ReduceOp.SUM, group=group)
    if world_size is None:
        world_size = dist.get_world_size(group)
    return reduced.div_(world_size)


@torch.no_grad()
def sync_module_gradients(module, group=None, bucket_bytes=16 * 1024 * 1024):
    """Average an unsharded module AFTER all accumulated backwards finish.

    Every rank must call at the same optimizer boundary with identical parameter
    schemas. Fixed name order avoids autograd-hook ordering races with FSDP.
    Missing local gradients contribute zero; globally unused parameters stay
    None, so AdamW does not apply weight decay/momentum to them. Loss scaling
    for gradient accumulation is the caller's responsibility.
    """
    if not dist.is_initialized() or dist.get_world_size(group) == 1:
        return
    params = [p for _, p in sorted(module.named_parameters()) if p.requires_grad]
    if not params:
        return
    if bucket_bytes <= 0:
        raise ValueError('bucket_bytes must be positive')
    # All-rank validation before entering any gradient buckets.
    status = torch.tensor([(int(p.grad is not None),
                            int(p.grad is not None and p.grad.layout != torch.strided))
                           for p in params], dtype=torch.int32, device=params[0].device)
    dist.all_reduce(status, op=dist.ReduceOp.SUM, group=group)
    status = status.cpu().tolist()
    if any(sparse for _, sparse in status):
        raise RuntimeError('External memory gradient synchronization requires dense gradients on every rank')
    world_size = dist.get_world_size(group)

    def reduce_bucket(bucket, dtype):
        flat = torch.cat([p.grad.detach().to(dtype).reshape(-1) if p.grad is not None
                          else torch.zeros(p.numel(), device=p.device, dtype=dtype) for p in bucket])
        dist.all_reduce(flat, op=dist.ReduceOp.SUM, group=group)
        flat.div_(world_size)
        offset = 0
        for p in bucket:
            value = flat[offset:offset + p.numel()].view_as(p).to(p.dtype)
            if p.grad is None or not p.grad.is_contiguous():
                p.grad = value.clone(memory_format=torch.contiguous_format)
            else:
                p.grad.copy_(value)
            offset += p.numel()

    bucket, size, key = [], 0, None
    for p, (used, _) in zip(params, status):
        if not used:
            continue
        dtype = torch.float32 if p.dtype in (torch.float16, torch.bfloat16) else p.dtype
        param_key = (p.device, dtype)
        num_bytes = p.numel() * torch.empty((), dtype=dtype).element_size()
        if bucket and (param_key != key or size + num_bytes > bucket_bytes):
            reduce_bucket(bucket, key[1])
            bucket, size = [], 0
        bucket.append(p)
        size += num_bytes
        key = param_key
    if bucket:
        reduce_bucket(bucket, key[1])


def barrier():
    if dist.is_initialized():
        dist.barrier()

def launch_distributed_job(backend: str='nccl'):
    rank = int(os.environ['RANK'])
    local_rank = int(os.environ['LOCAL_RANK'])
    world_size = int(os.environ['WORLD_SIZE'])
    host = os.environ['MASTER_ADDR']
    port = int(os.environ['MASTER_PORT'])
    if ':' in host:
        init_method = f'tcp://[{host}]:{port}'
    else:
        init_method = f'tcp://{host}:{port}'
    dist.init_process_group(rank=rank, world_size=world_size, backend=backend, init_method=init_method, timeout=timedelta(minutes=30))
    torch.cuda.set_device(local_rank)

class EMA_FSDP:

    def __init__(self, fsdp_module: torch.nn.Module, decay: float=0.999):
        self.decay = decay
        self.shadow = {}
        self._init_shadow(fsdp_module)

    @torch.no_grad()
    def _init_shadow(self, fsdp_module):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        with FSDP.summon_full_params(fsdp_module, writeback=False):
            for n, p in fsdp_module.module.named_parameters():
                self.shadow[n] = p.detach().clone().float().cpu()

    @torch.no_grad()
    def update(self, fsdp_module):
        d = self.decay
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        with FSDP.summon_full_params(fsdp_module, writeback=False):
            for n, p in fsdp_module.module.named_parameters():
                self.shadow[n].mul_(d).add_(p.detach().float().cpu(), alpha=1.0 - d)

    def state_dict(self):
        return self.shadow

    def load_state_dict(self, sd):
        self.shadow = {k: v.clone() for k, v in sd.items()}

    def copy_to(self, fsdp_module):
        from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
        with FSDP.summon_full_params(fsdp_module, writeback=True):
            for n, p in fsdp_module.module.named_parameters():
                if n in self.shadow:
                    p.data.copy_(self.shadow[n].to(p.dtype, device=p.device))
