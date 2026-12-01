import argparse
import json
import math
import os
import random
import sys
import time
from functools import partial

import numpy as np
import torch
import torch.multiprocessing as _tmp
_tmp.set_sharing_strategy('file_system')
import torch.distributed as dist
import torch.nn.functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader, DistributedSampler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.data import FeatureStore, SlideInstructDataset, collate_train, IMG_PLACEHOLDER
from src.vqa_model import WSIVQA
from src import objectives
from src.global_batch import ExactGlobalBatchSampler, validate_exact_batch_args
from src.validation_checkpoint import (add_validation_args, validate_validation_args, ValidationDataset,
                                      RankStrideSampler, collate_validation, evaluate_validation,
                                      validation_due, ValidationCheckpoint)
from src.checkpoint_schedule import (add_checkpoint_args, validate_checkpoint_args,
                                     checkpoint_targets, save_trainable_snapshot)
from src.lr_schedule import add_lr_args, normalize_lr_args, build_lr_scheduler


def get_args():
    p = argparse.ArgumentParser()
    p.add_argument('--stage', type=int, required=True, choices=[1, 2])
    p.add_argument('--llm_path', default='inputs/models/Qwen2.5-7B-Instruct')
    p.add_argument('--train_json', required=True)
    p.add_argument('--output_dir', required=True)
    p.add_argument('--compressor', default='tcssa')
    p.add_argument('--num_slots', type=int, default=32)
    p.add_argument('--top_k', type=int, default=2)
    p.add_argument('--compressor_ckpt', default=None, help='MoE classification pretraining ckpt')
    p.add_argument('--init_from', default=None, help='stage-1 output dir (compressor.pt, projector.pt)')
    p.add_argument('--finetune_compressor', action='store_true')
    p.add_argument('--aux_weight', type=float, default=0.1)
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--moe_lr', type=float, default=1e-4)
    p.add_argument('--weight_decay', type=float, default=0.01)
    p.add_argument('--warmup_ratio', type=float, default=0.03)
    p.add_argument('--epochs', type=float, default=1.0)
    p.add_argument('--bs', type=int, default=8)
    p.add_argument('--accum', type=int, default=8)
    p.add_argument('--global_batch_size', type=int, default=argparse.SUPPRESS,
                   help='exact valid examples/update; overrides --accum with equal DDP rounds and zero-weight filler batches')
    p.add_argument('--max_len', type=int, default=1024)
    p.add_argument('--max_patches', type=int, default=None)
    p.add_argument('--lora_r', type=int, default=64)
    p.add_argument('--lora_alpha', type=int, default=128)
    p.add_argument('--full_ft', action='store_true', help='stage 2: train ALL reader parameters (no LoRA); FSDP if world > 1')
    p.add_argument('--fsdp_strategy', default='full', choices=['full', 'grad_op'])
    p.add_argument('--llm_wd', type=float, default=0.0, help='weight decay of the reader in --full_ft (SlideChat: 0)')
    p.add_argument('--train_projector_s2', action='store_true', help='also train projector in stage 2')
    p.add_argument('--s2_train_compressor', action='store_true', help='also train compressor in stage 2')
    p.add_argument('--num_evidence', type=int, default=0, help="evidence slots for compressor='qev'")
    p.add_argument('--proj_norm', action='store_true', help='RMS-normalise projector outputs to the text-embedding scale')
    p.add_argument('--proj_center', action='store_true', help='evidence-centred projection (cohort-mean removal + norm + slot embedding)')
    p.add_argument('--recurrent_loops', type=int, default=0, help='shared evidence-refiner iterations after the projector')
    p.add_argument('--recurrent_independent', action='store_true', help='use independent refiner blocks instead of parameter sharing')
    p.add_argument('--register_mode', choices=['off', 'static', 'conditioned'], default=argparse.SUPPRESS)
    p.add_argument('--register_count', type=int, default=argparse.SUPPRESS)
    p.add_argument('--register_width', type=int, default=argparse.SUPPRESS)
    p.add_argument('--register_seed', type=int, default=argparse.SUPPRESS)
    p.add_argument('--register_location', choices=['postcompress', 'precompress'], default=argparse.SUPPRESS)
    p.add_argument('--blind', action='store_true', help='train without any visual tokens')
    p.add_argument('--subset', type=int, default=None)
    p.add_argument('--mc_only', action='store_true')
    p.add_argument('--save_every', type=int, default=0, help='optimizer steps; 0 = only at end')
    p.add_argument('--save_epoch_ckpt', action='store_true', help='--full_ft with FSDP: also save the full reader after every epoch but the last (<output_dir>/epoch<n>)')
    p.add_argument('--num_workers', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--max_steps', type=int, default=0)
    p.add_argument('--resume_dir', default=None, help='stage-2 step checkpoint dir (lora_adapter, projector.pt, ...)')
    p.add_argument('--resume_step', type=int, default=0, help='optimizer steps already done (LR schedule fast-forward)')
    p.add_argument('--grad_ckpt', type=int, default=0)
    p.add_argument('--split_mod', type=int, default=0, help='train only on samples with orig_idx %% mod == rem')
    p.add_argument('--split_rem', type=int, default=0)
    p.add_argument('--legacy_bugs', action='store_true',
                   help='reproduce released-code bugs: no padding mask in the compressor + misaligned prompt mask')
    add_validation_args(p)
    add_checkpoint_args(p)
    add_lr_args(p)
    objectives.add_args(p)
    return p.parse_args()


def setup():
    if 'RANK' in os.environ:
        dist.init_process_group('nccl')
        r, w, lr = int(os.environ['RANK']), int(os.environ['WORLD_SIZE']), int(os.environ['LOCAL_RANK'])
        torch.cuda.set_device(lr)
        return r, w, lr
    torch.cuda.set_device(0)
    return 0, 1, 0


def main():
    if os.environ.get('TCSSA_DUMP_STACK'):
        import faulthandler
        faulthandler.dump_traceback_later(int(os.environ['TCSSA_DUMP_STACK']), repeat=True)
    args = get_args()
    validate_exact_batch_args(args)
    validate_validation_args(args)
    scheduled_checkpoints = validate_checkpoint_args(args)
    normalize_lr_args(args)
    for key, default in dict(register_mode='off', register_count=4, register_width=128, register_seed=43,
                             register_location='postcompress').items():
        if not hasattr(args, key):
            setattr(args, key, default)
    if args.register_mode != 'off' and (args.full_ft or args.blind):
        raise ValueError('Register experiment requires visual inputs and a frozen/LoRA reader')
    if args.register_mode != 'off' and args.register_location == 'postcompress' and args.stage != 2:
        raise ValueError('Legacy post-compression register protocol supports stage 2 only')
    if args.register_location == 'precompress':
        if args.register_mode == 'off' or args.objective not in ('lm', 'rea') or args.resume_dir:
            raise ValueError('Pre-compression registers require an enabled mode, LM/REA objective, and complete stage initialization')
        if args.stage == 1 and (not args.finetune_compressor or args.init_from):
            raise ValueError('Pre-compression stage1 trains router/experts from stage0; do not reuse an old stage1')
        if args.stage == 2 and (not args.init_from or not args.s2_train_compressor or not args.train_projector_s2):
            raise ValueError('Pre-compression stage2 requires its own stage1 and trainable compressor/projector')
    rank, world, local = setup()
    if args.validation_json and world > 1:


        dist.barrier()
    torch.manual_seed(args.seed + rank); random.seed(args.seed + rank); np.random.seed(args.seed + rank)
    dev = torch.device('cuda', local)
    if rank == 0:
        os.makedirs(args.output_dir, exist_ok=True)
        json.dump(vars(args), open(os.path.join(args.output_dir, 'args.json'), 'w'), indent=1)
    if (hasattr(args, 'global_batch_size') or args.validation_json) and world > 1:
        dist.barrier()
    log_f = open(os.path.join(args.output_dir, 'train.log'), 'a') if rank == 0 else None

    def log(*a):
        if rank == 0:
            s = time.strftime('%m-%d %H:%M:%S ') + ' '.join(str(x) for x in a)
            print(s, flush=True); log_f.write(s + '\n'); log_f.flush()

    fsdp_run = args.full_ft and world > 1
    model = WSIVQA(args.llm_path, compressor=args.compressor, num_slots=args.num_slots, top_k=args.top_k,
                   compressor_ckpt=args.compressor_ckpt, grad_ckpt=bool(args.grad_ckpt) and not fsdp_run,
                   num_evidence=args.num_evidence, proj_norm=args.proj_norm, proj_center=args.proj_center,
                   recurrent_loops=args.recurrent_loops, recurrent_independent=args.recurrent_independent,
                   register_mode=args.register_mode, register_count=args.register_count,
                   register_width=args.register_width, register_seed=args.register_seed,
                   register_location=args.register_location)
    if args.init_from:
        model.load_trainable(args.init_from, lora=False)
        log('init compressor/projector from', args.init_from)

    for p_ in model.llm.parameters():
        p_.requires_grad = False
    groups = []
    if args.stage == 1:
        for p_ in model.projector.parameters():
            p_.requires_grad = True
        groups.append({'params': list(model.projector.parameters()), 'lr': args.lr})
        for p_ in model.compressor.parameters():
            p_.requires_grad = args.finetune_compressor
        if args.finetune_compressor:
            groups.append({'params': [q for q in model.compressor.parameters() if q.requires_grad], 'lr': args.moe_lr})
    else:
        if args.full_ft:
            model.llm.float()
            for p_ in model.llm.parameters():
                p_.requires_grad = True
        else:
            model.enable_lora(args.lora_r, args.lora_alpha)
        for p_ in model.compressor.parameters():
            p_.requires_grad = args.s2_train_compressor
        for p_ in model.projector.parameters():
            p_.requires_grad = args.train_projector_s2
        groups.append({'params': [q for q in model.llm.parameters() if q.requires_grad], 'lr': args.lr})
        if args.train_projector_s2:
            groups.append({'params': list(model.projector.parameters()), 'lr': args.moe_lr})
        if args.s2_train_compressor:
            groups.append({'params': list(model.compressor.parameters()), 'lr': args.moe_lr})
    if model.refiner is not None:
        groups.append({'params': list(model.refiner.parameters()), 'lr': args.moe_lr})
    if model.register_connector is not None:
        groups.append({'params': list(model.register_connector.parameters()), 'lr': args.moe_lr})
    if model.patch_registers is not None:
        groups.append({'params': list(model.patch_registers.parameters()), 'lr': args.moe_lr})
    extra = objectives.build(args, model)
    if extra is not None and len(list(extra.parameters())) > 0:
        groups.append({'params': list(extra.parameters()), 'lr': args.moe_lr})
    if args.resume_dir:
        if model.register_connector is None and os.path.exists(os.path.join(args.resume_dir, 'register_connector.pt')):
            raise ValueError('Cannot resume a register checkpoint with register_mode=off')
        from peft import set_peft_model_state_dict
        from peft.utils import load_peft_weights
        if args.stage == 2:
            set_peft_model_state_dict(model.llm, load_peft_weights(os.path.join(args.resume_dir, 'lora_adapter'), device='cpu'))
        model.projector.load_state_dict(torch.load(os.path.join(args.resume_dir, 'projector.pt'), map_location='cpu'))
        if os.path.exists(os.path.join(args.resume_dir, 'compressor.pt')):
            model.compressor.load_state_dict(torch.load(os.path.join(args.resume_dir, 'compressor.pt'), map_location='cpu'))
        if model.refiner is not None:
            model.refiner.load_state_dict(torch.load(os.path.join(args.resume_dir, 'refiner.pt'), map_location='cpu'))
        if model.register_connector is not None:
            payload = torch.load(os.path.join(args.resume_dir, 'register_connector.pt'), map_location='cpu', weights_only=True)
            if payload['config'] != model.register_config:
                raise ValueError('Resumed register configuration mismatch')
            model.register_connector.load_state_dict(payload['state_dict'])
        if extra is not None and os.path.exists(os.path.join(args.resume_dir, 'extra.pt')):
            extra.load_state_dict(torch.load(os.path.join(args.resume_dir, 'extra.pt'), map_location='cpu'))
    use_fsdp = args.full_ft and world > 1
    if not use_fsdp:
        model.to(dev)
    if extra is not None:
        extra.to(dev)
        if world > 1:
            for p_ in extra.parameters():
                dist.broadcast(p_.data, 0)
    n_tr = sum(q.numel() for g in groups for q in g['params'])
    log(f'trainable params: {n_tr/1e6:.2f}M')

    store = FeatureStore(max_patches=args.max_patches, seed=args.seed + rank)
    ds = SlideInstructDataset(args.train_json, model.tokenizer, store, max_len=args.max_len,
                              subset=args.subset, seed=args.seed, mc_only=args.mc_only,
                              load_feats=not args.blind, split_mod=args.split_mod, split_rem=args.split_rem)
    objectives.attach_dataset(args, ds, store)
    if args.legacy_bugs:
        ds.legacy_mask = True
        model.legacy_nomask = True
        log('LEGACY BUGS ENABLED (no padding mask, misaligned prompt mask)')
    validation_loader = validation_tracker = training_generator = None
    loader_kwargs = {}
    if args.validation_json:
        validation_store = FeatureStore(max_patches=args.max_patches, seed=args.seed, per_slide=True)
        validation_ds = ValidationDataset(args.validation_json, model.tokenizer, validation_store, max_len=args.max_len)


        validation_loader = DataLoader(validation_ds, batch_size=args.validation_batch_size,
            sampler=RankStrideSampler(len(validation_ds), rank, world), num_workers=0,
            collate_fn=partial(collate_validation, pad_id=model.pad_id), pin_memory=True,
            generator=torch.Generator().manual_seed(args.seed))
        training_generator = torch.Generator().manual_seed(args.seed + rank)
        loader_kwargs['generator'] = training_generator
        validation_tracker = ValidationCheckpoint(args.output_dir, args.stage, rank, world, dev,
                                                   source=validation_ds.source)
        log('validation:', json.dumps(validation_ds.source, sort_keys=True), 'metric=', args.validation_metric)
    exact_batch = None
    if hasattr(args, 'global_batch_size'):
        exact_batch = ExactGlobalBatchSampler(len(ds), args.bs, args.global_batch_size, rank, world, args.seed)
        sampler = exact_batch
        dl = DataLoader(ds, batch_sampler=exact_batch, num_workers=args.num_workers,
                        collate_fn=partial(collate_train, pad_id=model.pad_id), pin_memory=True,
                        persistent_workers=args.num_workers > 0, prefetch_factor=4 if args.num_workers > 0 else None,
                        **loader_kwargs)
        local_accum = exact_batch.local_rounds
        args.global_batch_schedule = dict(exact_batch.metadata(), ignored_accum_argument=args.accum)
        if rank == 0:
            with open(os.path.join(args.output_dir, 'args.json'), 'w') as handle:
                json.dump(vars(args), handle, indent=1)
        log('exact global batch schedule:', json.dumps(args.global_batch_schedule, sort_keys=True))
    else:
        sampler = DistributedSampler(ds, num_replicas=world, rank=rank, shuffle=True, seed=args.seed) if world > 1 else None
        dl = DataLoader(ds, batch_size=args.bs, sampler=sampler, shuffle=sampler is None,
                        num_workers=args.num_workers, collate_fn=partial(collate_train, pad_id=model.pad_id),
                        pin_memory=True, drop_last=True, persistent_workers=args.num_workers > 0,
                        prefetch_factor=4 if args.num_workers > 0 else None, **loader_kwargs)
        local_accum = args.accum
    steps_per_epoch = len(dl) // local_accum
    if scheduled_checkpoints and len(dl) % local_accum:
        raise ValueError('Trainable checkpoint schedules require complete optimizer updates at every epoch boundary')
    total = int(math.ceil(steps_per_epoch * args.epochs))
    if args.max_steps:
        total = min(total, args.max_steps)
    if (exact_batch is not None or validation_loader is not None or scheduled_checkpoints) and total <= 0:
        raise ValueError('Exact global batch/validation training needs a positive optimizer-step budget')
    if use_fsdp:
        from src import dist_ft
        ddp = dist_ft.wrap(model, local, args.fsdp_strategy, act_ckpt=bool(args.grad_ckpt))
        groups = dist_ft.param_groups(ddp, args)
        if extra is not None and len(list(extra.parameters())) > 0:
            groups.append({'params': list(extra.parameters()), 'lr': args.moe_lr, 'weight_decay': args.weight_decay})
        log(f'FSDP ({args.fsdp_strategy}) full fine-tuning: {sum(p_.numel() for g in groups for p_ in g["params"]) / 1e6:.1f}M local params, '
            f'peak mem after wrap {torch.cuda.max_memory_allocated(dev) / 2**30:.1f} GB')
    elif args.full_ft:
        for g in groups:
            if any(p_ is q for q in model.llm.parameters() for p_ in g['params'][:1]):
                g['weight_decay'] = args.llm_wd
    opt = torch.optim.AdamW(groups, weight_decay=args.weight_decay)
    sch = build_lr_scheduler(opt, args, total)
    effective_bs = exact_batch.global_batch_size if exact_batch is not None else args.bs * args.accum * world
    log(f'samples={len(ds)} world={world} eff_bs={effective_bs} steps/epoch={steps_per_epoch} total_steps={total}')

    if not use_fsdp:
        ddp = DDP(model, device_ids=[local], find_unused_parameters=False) if world > 1 else model
    core = model
    component_audit = None
    if model.patch_registers is not None:
        from src.trainable_audit import parameter_digest, gradient_summary
        audited_modules = dict(router=model.compressor.gate, experts=model.compressor.experts,
                               projector=model.projector, registers=model.patch_registers)
        component_audit = dict(stage=args.stage, rank=rank, init_from=args.init_from,
                               compressor_ckpt=args.compressor_ckpt,
                               reader_trainable_parameters=sum(p.numel() for p in model.llm.parameters() if p.requires_grad),
                               initial={k: parameter_digest(v) for k, v in audited_modules.items()})
    model.train()
    if (args.stage == 2 and not args.s2_train_compressor) or (args.stage == 1 and not args.finetune_compressor):
        core.compressor.eval()

    step = 0; micro = 0; ep = 0
    if args.resume_step:
        for _ in range(args.resume_step):
            sch.step()
        step = args.resume_step; ep = args.resume_step // max(steps_per_epoch, 1)
        log(f'RESUMED from {args.resume_dir} at step {step} (epoch {ep}); optimizer moments re-initialised, '
            f'data order of the remaining epoch re-sampled')
    t0 = time.time(); acc_loss = acc_aux = acc_extra = 0.0; acc_n = 0; step0 = step
    valid_micro_seen = filler_micro_seen = 0
    last_validation_step = None

    def run_validation(epoch_batches, epoch_complete=False, final=False):
        nonlocal last_validation_step
        if validation_loader is None or not validation_due(step, args.validation_every,
                epoch_complete=epoch_complete, final=final, last_step=last_validation_step):
            return
        metrics = evaluate_validation(core, validation_loader, args.validation_metric, dev)
        position = dict(optimizer_steps=step, epoch=ep, micro_batches_total=micro,
                        micro_batches_in_epoch=epoch_batches, epoch_complete=epoch_complete,
                        next_epoch=ep + int(epoch_complete),
                        next_micro_batch_in_epoch=0 if epoch_complete else epoch_batches,
                        accumulation=local_accum, pending_micro_batches=micro % local_accum,
                        sampler_type=type(sampler).__name__ if sampler is not None else 'RandomSampler',
                        sampler_epoch=ep, sampler_seed=args.seed, total_optimizer_steps=total,
                        steps_per_epoch=steps_per_epoch, valid_micro_seen=valid_micro_seen,
                        filler_micro_seen=filler_micro_seen,
                        global_batch_schedule=getattr(args, 'global_batch_schedule', None),
                        feature_store_rng_main_process=store.rng.get_state())
        improved = validation_tracker.save_if_improved(core, extra, opt, sch, step, metrics, position,
            generators={'training_loader': training_generator, 'validation_loader': validation_loader.generator})
        last_validation_step = step
        log('validation', json.dumps(dict(metrics, step=step, improved=improved), sort_keys=True))

    done = False
    while not done:
        if sampler is not None:
            sampler.set_epoch(ep)
        for epoch_batches, batch in enumerate(dl, start=1):
            ids = batch['input_ids'].to(dev, non_blocking=True)
            att = batch['attention_mask'].to(dev, non_blocking=True)
            lab = batch['labels'].to(dev, non_blocking=True)
            feats = batch['feats'].to(dev, non_blocking=True)
            fm = batch['feat_mask'].to(dev, non_blocking=True)
            if args.blind:
                keep = ids != core.img_id

                ids, att, lab = objectives.drop_placeholder(ids, att, lab, keep, core.pad_id)
            valid_micro = exact_batch is None or exact_batch.is_valid(micro)

            filler_totals = dict(getattr(args, '_supervision_totals', {})) if not valid_micro else None
            sync = (micro + 1) % local_accum == 0
            ctx = ddp.no_sync() if (world > 1 and not sync and not use_fsdp) else torch.autocast('cuda', enabled=False)
            with ctx:
                with torch.autocast('cuda', dtype=torch.bfloat16):
                    if args.blind:
                        out, aux = ddp(ids, att, lab, feats, fm, vis_override=torch.zeros(ids.shape[0], 0, core.llm.config.hidden_size, device=dev))
                        loss = out.loss
                        ex_loss = torch.zeros((), device=dev)
                    else:
                        loss, aux, ex_loss = objectives.compute_loss(args, ddp, core, extra, batch, ids, att, lab, feats, fm, dev)
                    total_loss = loss + args.aux_weight * aux + ex_loss
                if exact_batch is None:
                    (total_loss / args.accum).backward()
                else:

                    (total_loss * exact_batch.loss_scale(micro)).backward()
            if valid_micro:
                acc_loss += loss.item(); acc_aux += float(aux); acc_extra += float(ex_loss); acc_n += 1
                valid_micro_seen += 1
            else:
                filler_micro_seen += 1
                if hasattr(args, '_supervision_totals'):
                    args._supervision_totals = filler_totals
            micro += 1
            if sync:
                if world > 1:
                    from src import dist_ft
                    dist_ft.allreduce_grads(extra, world)
                if component_audit is not None and 'first_gradients' not in component_audit:
                    component_audit['first_gradients'] = {k: gradient_summary(v) for k, v in audited_modules.items()}
                    if any(not s['finite'] or s['with_gradient'] != s['trainable'] or not s['nonzero_gradient']
                           for s in component_audit['first_gradients'].values()):
                        raise RuntimeError('Trainable register interface component lacks finite nonzero gradients')
                if use_fsdp:
                    ddp.clip_grad_norm_(1.0)
                    if extra is not None:
                        torch.nn.utils.clip_grad_norm_(list(extra.parameters()), 1.0)
                else:
                    torch.nn.utils.clip_grad_norm_([q for g in groups for q in g['params']], 1.0)
                opt.step(); sch.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % args.log_every == 0 or step == 1:
                    if exact_batch is not None and world > 1:
                        stats = torch.tensor([acc_loss, acc_aux, acc_extra, acc_n], device=dev, dtype=torch.float64)
                        dist.all_reduce(stats)
                        acc_loss, acc_aux, acc_extra, acc_n = stats.tolist()
                    el = time.time() - t0
                    log(f'ep {ep} step {step}/{total} loss {acc_loss/acc_n:.4f} aux {acc_aux/acc_n:.4f} '
                        f'extra {acc_extra/acc_n:.4f} lr {sch.get_last_lr()[0]:.2e} '
                        f'{el/max(step-step0,1):.2f}s/step eta {(total-step)*el/max(step-step0,1)/3600:.2f}h '
                        f'mem {torch.cuda.max_memory_allocated(dev) / 2**30:.1f}G')
                    acc_loss = acc_aux = acc_extra = 0.0; acc_n = 0
                if scheduled_checkpoints:
                    targets = checkpoint_targets(step, steps_per_epoch, args.save_every,
                                                 args.save_after_epoch, args.save_epoch_trainable)
                    if targets:
                        failure = None
                        try:
                            if rank == 0:
                                for target in targets:
                                    path = save_trainable_snapshot(core, extra, args.output_dir, args.stage, target)
                                    log('saved checkpoint:', path, 'step=', step,
                                        'epoch_completed=', target['epoch_completed'], 'reason=', target['reason'])
                        except Exception as error:
                            failure = error
                        if world > 1:
                            failed = torch.tensor(int(failure is not None), device=dev)
                            dist.all_reduce(failed)
                            if failed.item():
                                raise RuntimeError(f'Trainable checkpoint save failed: {failure or "rank 0 failed"}') from failure
                        elif failure is not None:
                            raise failure
                elif args.save_every and step % args.save_every == 0 and rank == 0 and not args.full_ft:
                    core.save_trainable(os.path.join(args.output_dir, f'step{step}'), lora=args.stage == 2)
                    if extra is not None:
                        torch.save(extra.state_dict(), os.path.join(args.output_dir, f'step{step}', 'extra.pt'))
                run_validation(epoch_batches, epoch_complete=epoch_batches == len(dl), final=step >= total)
                if step >= total:
                    done = True
                    break
        run_validation(epoch_batches, epoch_complete=epoch_batches == len(dl), final=done)
        if args.save_epoch_ckpt and use_fsdp and not done:
            dist_ft.save_full(ddp, core, os.path.join(args.output_dir, f'epoch{ep + 1}'), rank, extra)
            log(f'saved epoch {ep + 1} (full reader)')
        ep += 1
    if use_fsdp:
        from src import dist_ft
        dist_ft.save_full(ddp, core, os.path.join(args.output_dir, 'final'), rank, extra)
        log('saved final (full reader); total time %.2fh' % ((time.time() - t0) / 3600))
    elif rank == 0:
        if args.full_ft:
            d_ = os.path.join(args.output_dir, 'final')
            os.makedirs(os.path.join(d_, 'llm'), exist_ok=True)
            core.llm.to(torch.bfloat16).save_pretrained(os.path.join(d_, 'llm'), safe_serialization=True, max_shard_size='5GB')
            core.tokenizer.save_pretrained(os.path.join(d_, 'llm'))
        core.save_trainable(os.path.join(args.output_dir, 'final'), lora=args.stage == 2)
        if extra is not None:
            torch.save(extra.state_dict(), os.path.join(args.output_dir, 'final', 'extra.pt'))
        log('saved final; total time %.2fh' % ((time.time() - t0) / 3600))
    if getattr(args, 'supervision_control', 'off') != 'off':
        budget = dict(getattr(args, '_supervision_totals', {}), control=args.supervision_control,
                      rank=rank, world_size=world, optimizer_steps=step, micro_batch=args.bs,
                      accumulation=local_accum, elapsed_seconds=time.time() - t0,
                      peak_allocated_gb=torch.cuda.max_memory_allocated(dev) / 2**30)
        if exact_batch is not None:
            budget['global_batch_schedule'] = args.global_batch_schedule
            budget['filler_microbatches_excluded'] = filler_micro_seen
        with open(os.path.join(args.output_dir, f'supervision_budget_rank{rank}.json'), 'w') as handle:
            json.dump(budget, handle, indent=2)
    runtime = dict(rank=rank, world_size=world, optimizer_steps=step, micro_batch=args.bs,
                   accumulation=local_accum, samples=len(ds), elapsed_seconds=time.time() - t0,
                   peak_allocated_gb=torch.cuda.max_memory_allocated(dev) / 2**30,
                   register_config=core.register_config)
    if component_audit is not None:
        component_audit['final'] = {k: parameter_digest(v) for k, v in audited_modules.items()}
        component_audit['updated'] = {k: component_audit['initial'][k] != v for k, v in component_audit['final'].items()}
        with open(os.path.join(args.output_dir, f'trainable_audit_rank{rank}.json'), 'w') as handle:
            json.dump(component_audit, handle, indent=2)
        if not all(component_audit['updated'].values()):
            raise RuntimeError('Trainable register interface component did not change')
    if exact_batch is not None:
        runtime.update(global_batch_schedule=args.global_batch_schedule,
                       valid_microbatches=valid_micro_seen, filler_microbatches=filler_micro_seen,
                       valid_samples=valid_micro_seen * args.bs)
    with open(os.path.join(args.output_dir, f'runtime_rank{rank}.json'), 'w') as handle:
        json.dump(runtime, handle, indent=2)
    if validation_tracker is not None:
        if world > 1:
            dist.barrier()
        validation_tracker.finalize()
        log('selected best checkpoint:', validation_tracker.best['checkpoint'],
            f"{validation_tracker.best['metric']}={validation_tracker.best['score']:.6f}")
    if world > 1:
        dist.barrier(); dist.destroy_process_group()


if __name__ == '__main__':
    main()
