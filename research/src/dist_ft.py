import os
from functools import partial

import torch
import torch.distributed as dist
from torch.distributed.fsdp import (BackwardPrefetch, FullStateDictConfig, FullyShardedDataParallel as FSDP,
                                    MixedPrecision, ShardingStrategy, StateDictType)
from torch.distributed.fsdp.wrap import lambda_auto_wrap_policy

_PREFIXES = ('_fsdp_wrapped_module.', '_checkpoint_wrapped_module.', 'module.')


def clean(name):
    for p in _PREFIXES:
        name = name.replace(p, '')
    return name


def wrap(model, local, strategy='full', reduce_bf16=True, act_ckpt=True):


    layers = {id(m) for m in model._base().model.layers}
    policy = partial(lambda_auto_wrap_policy, lambda_fn=lambda m: id(m) in layers)
    mp = MixedPrecision(param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16 if reduce_bf16 else torch.float32,
                        buffer_dtype=torch.float32)
    st = {'full': ShardingStrategy.FULL_SHARD, 'grad_op': ShardingStrategy.SHARD_GRAD_OP}[strategy]
    fsdp = FSDP(model, auto_wrap_policy=policy, mixed_precision=mp, sharding_strategy=st, device_id=local,
                use_orig_params=True, limit_all_gathers=True, backward_prefetch=BackwardPrefetch.BACKWARD_PRE,
                sync_module_states=False)
    if act_ckpt:
        from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (CheckpointImpl, apply_activation_checkpointing,
                                                                                 checkpoint_wrapper)
        apply_activation_checkpointing(fsdp, checkpoint_wrapper_fn=partial(checkpoint_wrapper, checkpoint_impl=CheckpointImpl.NO_REENTRANT),
                                       check_fn=lambda m: id(m) in layers)
    return fsdp


def param_groups(fsdp_model, args):

    llm, vis = [], []
    for n, p in fsdp_model.named_parameters():
        if not p.requires_grad:
            continue
        (llm if clean(n).startswith('llm.') else vis).append(p)
    groups = [{'params': llm, 'lr': args.lr, 'weight_decay': args.llm_wd}]
    if vis:
        groups.append({'params': vis, 'lr': args.moe_lr, 'weight_decay': args.weight_decay})
    return groups


def allreduce_grads(module, world):


    if module is None or world <= 1:
        return
    ps = [p for p in module.parameters() if p.requires_grad]
    if not ps:
        return
    dev = ps[0].device
    flat = torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten().float() for p in ps] +
                     [torch.tensor([float(p.grad is not None) for p in ps], device=dev)])
    dist.all_reduce(flat, op=dist.ReduceOp.SUM)
    o = 0
    has = flat[-len(ps):]
    for i, p in enumerate(ps):
        n = p.numel()
        if has[i] > 0:
            p.grad = (flat[o:o + n] / world).view_as(p).to(p.dtype)
        else:
            p.grad = None
        o += n


def save_full(fsdp_model, core, out_dir, rank, extra=None):

    cfg = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
    with FSDP.state_dict_type(fsdp_model, StateDictType.FULL_STATE_DICT, cfg):
        sd = fsdp_model.state_dict()
    if rank == 0:
        sd = {clean(k): v for k, v in sd.items()}
        os.makedirs(os.path.join(out_dir, 'llm'), exist_ok=True)
        llm_sd = {k[len('llm.'):]: v.to(torch.bfloat16) for k, v in sd.items() if k.startswith('llm.')}
        core.llm.config.torch_dtype = torch.bfloat16
        core.llm.save_pretrained(os.path.join(out_dir, 'llm'), state_dict=llm_sd, safe_serialization=True, max_shard_size='5GB')
        core.tokenizer.save_pretrained(os.path.join(out_dir, 'llm'))
        for part in ('compressor', 'projector'):
            torch.save({k[len(part) + 1:]: v for k, v in sd.items() if k.startswith(part + '.')}, os.path.join(out_dir, f'{part}.pt'))
        if extra is not None:
            torch.save(extra.state_dict(), os.path.join(out_dir, 'extra.pt'))
    if dist.is_initialized():
        dist.barrier()
