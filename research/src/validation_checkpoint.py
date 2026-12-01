from collections import Counter
from contextlib import contextmanager, nullcontext
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import tempfile

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Sampler

from .data import SlideInstructDataset, collate_train, slide_id_from_image_path


VALIDATION_GROUPS = ('caption', 'official_closed', 'official_open', 'supplementary', 'evidence')
RESUME_NOTE = dict(exact_resume_supported=False,
                   limitation='DataLoader worker RNG and prefetch state are not captured; '
                              'CUDA RNG is captured only for the current rank device. '
                              'optimizer/RNG/sampler snapshots are recovery evidence only. '
                              'Model-only --resume_dir/--resume_step is not supported.')


def add_validation_args(parser):


    parser.add_argument('--validation_json', default=argparse.SUPPRESS)
    parser.add_argument('--validation_every', type=int, default=argparse.SUPPRESS,
                        help='optimizer steps; 0 = every completed epoch; always also validate at final')
    parser.add_argument('--validation_metric', choices=['token_nll', 'macro_group_nll'], default=argparse.SUPPRESS,
                        help='default/required: token_nll for stage 1, macro_group_nll for stage 2')
    parser.add_argument('--validation_batch_size', type=int, default=argparse.SUPPRESS)
    parser.add_argument('--log_every', type=int, default=argparse.SUPPRESS)


def validate_validation_args(args):
    for key, default in dict(validation_json=None, validation_every=0, validation_metric=None,
                             validation_batch_size=1, log_every=10).items():
        if not hasattr(args, key):
            setattr(args, key, default)
    if args.log_every < 1:
        raise ValueError('--log_every must be positive')
    if not args.validation_json:
        return
    if args.full_ft or args.blind or args.legacy_bugs:
        raise ValueError('--validation_json requires ordinary visual DDP/LoRA, not full_ft/FSDP, blind or legacy_bugs')
    if args.resume_dir or args.resume_step:
        raise ValueError('--validation_json does not support model-only resume; worker prefetch state is not captured')
    if args.validation_every < 0 or args.validation_batch_size < 1:
        raise ValueError('validation_every must be nonnegative and validation_batch_size positive')
    expected = 'token_nll' if args.stage == 1 else 'macro_group_nll'
    if args.validation_metric not in (None, expected):
        raise ValueError(f'Stage {args.stage} validation requires {expected}')
    args.validation_metric = expected
    output = Path(args.output_dir)
    if any(os.path.lexists(output / name) for name in
           ('args.json', 'train.log', 'final', 'validation', 'best', 'best.json', 'validation.jsonl')):
        raise FileExistsError('Validation selection requires a fresh output directory; existing checkpoints are immutable')


def validation_due(step, every, epoch_complete=False, final=False, last_step=None):
    return step > 0 and step != last_step and (final or
        (every > 0 and step % every == 0) or (every == 0 and epoch_complete))


class ValidationDataset(SlideInstructDataset):

    _plain_getitem = SlideInstructDataset.__getitem__

    def __init__(self, json_path, tokenizer, store, max_len=1024):
        if store.max_patches is not None and not store.per_slide:
            raise ValueError('Validation patch caps require deterministic per-slide sampling')
        super().__init__(json_path, tokenizer, store, max_len=max_len, filter_missing=False)
        counts = Counter()
        for index, row in enumerate(self.data):
            group = row.get('_validation_group')
            if group not in VALIDATION_GROUPS:
                raise ValueError(f'Validation row {index} has invalid _validation_group: {group!r}')
            counts[group] += 1
            questions = [c.get('value') for c in row.get('conversations', []) if c.get('from') == 'human']
            answers = [c.get('value') for c in row.get('conversations', []) if c.get('from') == 'gpt']
            if not questions or not isinstance(questions[-1], str) or not questions[-1].strip():
                raise ValueError(f'Validation row {index} has no question')
            if not answers or not isinstance(answers[-1], str) or not answers[-1].strip():
                raise ValueError(f'Validation row {index} has no answer target')
            sid = slide_id_from_image_path(row['image'][0])
            if not store.exists(sid):
                raise FileNotFoundError(f'Validation feature missing: {store.path(sid)}')
        self.groups = tuple(group for group in VALIDATION_GROUPS if counts[group])
        self.group_counts = {group: counts[group] for group in self.groups}
        if not self.groups:
            raise ValueError('Validation file is empty; no validation groups')
        self.source = dict(path=str(Path(json_path).resolve()),
                           sha256=hashlib.sha256(Path(json_path).read_bytes()).hexdigest(),
                           group_counts=self.group_counts, max_len=max_len,
                           max_patches=store.max_patches, patch_seed=store.seed)

    def __getitem__(self, index):
        item = self._plain_getitem(index)
        if not (item['labels'][1:] != -100).any():
            raise ValueError(f'Validation row {index} has zero supervised tokens after truncation')
        item['validation_group'] = self.data[index]['_validation_group']
        return item


def collate_validation(batch, pad_id):
    result = collate_train(batch, pad_id)
    result['validation_group'] = [item['validation_group'] for item in batch]
    return result


class RankStrideSampler(Sampler):

    def __init__(self, size, rank, world_size):
        if size < 0 or world_size < 1 or not 0 <= rank < world_size:
            raise ValueError('Invalid validation size/rank/world_size')
        self.indices = range(rank, size, world_size)

    def __iter__(self):
        return iter(self.indices)

    def __len__(self):
        return len(self.indices)


def capture_rng_state(generators=None):


    cuda = None
    if torch.cuda.is_initialized():
        device = torch.cuda.current_device()
        cuda = dict(device=device, state=torch.cuda.get_rng_state(device))
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch_cpu=torch.get_rng_state(),
                torch_cuda=cuda,
                generators={name: generator.get_state() for name, generator in (generators or {}).items()
                            if generator is not None})


def restore_rng_state(state, generators=None):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch_cpu'])
    if state['torch_cuda'] is not None:
        torch.cuda.set_rng_state(state['torch_cuda']['state'], state['torch_cuda']['device'])
    for name, generator in (generators or {}).items():
        if generator is not None:
            generator.set_state(state['generators'][name])


@contextmanager
def preserve_validation_state(core, generators=None):
    rng = capture_rng_state(generators)
    modes = [(module, module.training) for module in core.modules()]
    try:
        core.eval()
        yield
    finally:

        for module, training in modes:
            module.training = training
        restore_rng_state(rng, generators)


def _distributed():
    return dist.is_available() and dist.is_initialized()


def evaluate_validation(core, loader, metric, device):


    if metric not in ('token_nll', 'macro_group_nll'):
        raise ValueError(f'Unknown validation metric: {metric}')
    groups = tuple(loader.dataset.groups)
    expected = loader.dataset.group_counts
    if not groups or any(expected.get(group, 0) <= 0 for group in groups):
        raise ValueError('Validation group is empty')
    device = torch.device(device)
    group_index = {group: index for index, group in enumerate(groups)}
    stats = torch.zeros(len(groups) * 3 + 1, device=device, dtype=torch.float64)
    failure = None
    with preserve_validation_state(core, {'validation_loader': loader.generator}):
        if _distributed():
            dist.barrier()
        try:
            with torch.no_grad():
                for batch in loader:
                    tensors = [batch[key].to(device, non_blocking=True) for key in
                               ('input_ids', 'attention_mask', 'labels', 'feats', 'feat_mask')]
                    if not (tensors[2][:, 1:] != -100).any(dim=1).all():
                        raise ValueError('Validation row has zero supervised tokens')
                    context = torch.autocast('cuda', dtype=torch.bfloat16) if device.type == 'cuda' else nullcontext()
                    with context:
                        output, _ = core(*tensors, reduction='sum_count')
                    sums, counts = output.loss[:2]
                    if not (torch.isfinite(sums).all() and torch.isfinite(counts).all()) or (counts <= 0).any():
                        raise ValueError('Validation has nonfinite NLL or zero supervised tokens')
                    for index, group in enumerate(batch['validation_group']):
                        start = group_index[group] * 3
                        stats[start] += sums[index].double()
                        stats[start + 1] += counts[index].double()
                        stats[start + 2] += 1
        except Exception as error:
            failure = error
            stats[-1] = 1
        if _distributed():
            dist.all_reduce(stats)
            dist.barrier()
        if stats[-1].item():
            raise RuntimeError(f'validation failed on {int(stats[-1].item())} rank(s): '
                               f'{failure or "invalid validation row on another rank"}') from failure
    report = {}
    for group, (nll, tokens, rows) in zip(groups, stats[:-1].reshape(-1, 3).cpu().tolist()):
        if not math.isfinite(nll) or tokens <= 0 or rows != expected[group]:
            raise ValueError(f'Invalid validation coverage/tokens/NLL for group {group}')
        report[group] = dict(sum_nll=nll, tokens=int(tokens), rows=int(rows), token_nll=nll / tokens)
    total_nll = sum(group['sum_nll'] for group in report.values())
    total_tokens = sum(group['tokens'] for group in report.values())
    score = (total_nll / total_tokens if metric == 'token_nll' else
             sum(group['token_nll'] for group in report.values()) / len(report))
    if not math.isfinite(score):
        raise ValueError('Validation score must be finite')
    return dict(metric=metric, score=score, groups=report, sum_nll=total_nll, tokens=total_tokens,
                rows=sum(group['rows'] for group in report.values()))


def _atomic_json(path, payload):
    with tempfile.NamedTemporaryFile(mode='w', dir=path.parent, prefix=path.name + '.', suffix='.tmp',
                                     delete=False) as handle:
        json.dump(payload, handle, indent=2, allow_nan=False)
        handle.flush()
        os.fsync(handle.fileno())
        temporary = handle.name
    os.replace(temporary, path)


class ValidationCheckpoint:
    def __init__(self, output_dir, stage, rank, world_size, device, source=None):
        self.output = Path(output_dir).resolve()
        self.stage, self.rank, self.world_size = stage, rank, world_size
        self.device = torch.device(device)
        self.source = source
        self.best = None

    def _collective_action(self, action, rank0_only=False):
        failure = None
        try:
            if not rank0_only or self.rank == 0:
                action()
        except Exception as error:
            failure = error
        if _distributed():
            failed = torch.tensor(int(failure is not None), device=self.device)
            dist.all_reduce(failed)
            if failed.item():
                raise RuntimeError(f'Validation checkpoint save failed: {failure or "another rank failed"}') from failure
        elif failure is not None:
            raise failure

    def save_if_improved(self, core, extra, optimizer, scheduler, step, metrics, training_state, generators=None):
        score = metrics['score']
        if not math.isfinite(score):
            raise ValueError('Validation score must be finite')
        if self.best is not None and score >= self.best['score']:
            self._record_validation(step, metrics, False, self.best)
            return False
        directory = self.output / 'validation' / f'step{step:06d}'
        selected = dict(metrics, step=step, stage=self.stage, checkpoint=str(directory),
                        world_size=self.world_size, validation_source=self.source,
                        selection='strictly lower validation score; ties retain earlier checkpoint', resume=RESUME_NOTE)
        rng = capture_rng_state(generators)
        try:
            self._collective_action(lambda: directory.mkdir(parents=True, exist_ok=False), rank0_only=True)

            def save():
                torch.save(dict(rng=rng, training_state=training_state, rank=self.rank,
                                world_size=self.world_size, resume=RESUME_NOTE), directory / f'rank{self.rank}.pt')
                if self.rank == 0:
                    core.save_trainable(str(directory), lora=self.stage == 2)
                    torch.save(extra.state_dict() if extra is not None else None, directory / 'extra.pt')
                    torch.save(optimizer.state_dict(), directory / 'optimizer.pt')
                    torch.save(scheduler.state_dict(), directory / 'scheduler.pt')
            self._collective_action(save)

            self._collective_action(lambda: _atomic_json(directory / 'complete.json', selected), rank0_only=True)
            self._record_validation(step, metrics, True, selected)
            self._collective_action(lambda: _atomic_json(self.output / 'best.json', selected), rank0_only=True)
            self.best = selected
        finally:
            restore_rng_state(rng, generators)
        return True

    def _record_validation(self, step, metrics, improved, selected):
        record = dict(metrics, step=step, stage=self.stage, validation_source=self.source,
                      improved=improved, selected_step=selected['step'], selected_checkpoint=selected['checkpoint'])
        def write():
            with (self.output / 'validation.jsonl').open('a') as handle:
                handle.write(json.dumps(record, allow_nan=False, sort_keys=True) + '\n')
                handle.flush()
                os.fsync(handle.fileno())
        self._collective_action(write, rank0_only=True)

    def finalize(self):
        if self.best is None:
            raise RuntimeError('No validated checkpoint was saved')
        self._collective_action(lambda: os.symlink(os.path.relpath(self.best['checkpoint'], self.output),
                                                  self.output / 'best'), rank0_only=True)
